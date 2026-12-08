"""ResolveAI support agent.

Pipeline for one customer message:

1. Intent classification (BANKING77 model) -> intent + confidence
2. Safety routing: fraud/security intents and explicit requests for a person go
   straight to a human (with safe first steps from the help articles)
3. Tool planning: the LLM proposes tool calls (Ollama tool calling); calls are
   validated against an allow-list. If the LLM proposes nothing usable, a rule
   table keyed on intent decides. Missing references -> ask the customer
4. Retrieval: hybrid BM25 + dense search over the help articles, then rerank
5. Generation: the LLM answers ONLY from articles + tool results, citing [ids]
6. Guardrails: unsupported facts are removed, citations checked
7. Confidence-based routing: auto-answer / answer + human review / escalate
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import joblib

from resolveai import config
from resolveai.agent import db, guardrails, tools
from resolveai.agent.llm import OllamaClient
from resolveai.kb.store import KBResult, get_kb

# Intents where account data is needed, and which tool provides it.
INTENT_TOOL = {
    "pending_transfer": "get_transfer_status",
    "transfer_not_received_by_recipient": "get_transfer_status",
    "failed_transfer": "get_transfer_status",
    "declined_transfer": "get_transfer_status",
    "cancel_transfer": "get_transfer_status",
    "balance_not_updated_after_bank_transfer": "get_transfer_status",
    "Refund_not_showing_up": "get_refund_status",
    "request_refund": "get_refund_status",
    "card_arrival": "get_card_status",
    "card_delivery_estimate": "get_card_status",
}
# Fraud / security: always a human, flagged urgent.
SECURITY_INTENTS = {
    "compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone",
    "card_payment_not_recognised", "cash_withdrawal_not_recognised",
    "direct_debit_payment_not_recognised", "transaction_charged_twice",
}
# Which intents each tool is relevant to (LLM tool calls outside these are dropped).
TOOL_INTENTS: dict[str, set[str]] = {}
for _intent, _tool in INTENT_TOOL.items():
    TOOL_INTENTS.setdefault(_tool, set()).add(_intent)
TOOL_INTENTS["get_card_status"] |= {"card_not_working", "activate_my_card", "card_about_to_expire",
                                    "get_physical_card", "order_physical_card"}
# The customer is asking about their OWN transfer/refund (vs a general policy question).
PERSONAL = re.compile(
    r"\bmy\b|\bI (?:sent|made|transferred|paid|ordered|requested|just)\b"
    r"|\b(?:the|this|that) (?:transfer|refund|payment|money)\b",
    re.I,
)
# Reranker logits for in-scope questions centre around +5 and for out-of-scope around -9
# on the evaluation set, so the logistic is centred at -4 (see docs/model_card.md).
RETRIEVAL_CENTER, RETRIEVAL_SCALE = -4.0, 2.0
DATA_BACKED_FLOOR = 0.80
AUTO_THRESHOLD = 0.75
REVIEW_THRESHOLD = 0.50

SYSTEM_PROMPT = """You are ResolveAI, the support assistant for ResolveBank (a fictional demo bank).
Rules:
- Answer ONLY with facts from the HELP ARTICLES and ACCOUNT DATA below. Never invent amounts, dates, timelines or policies.
- If the answer is not in the context, say you are not sure and that a support agent can help.
- Cite the article id in square brackets after each fact you use from an article, e.g. [refund-timeline].
- The customer has ALREADY been told the status from ACCOUNT DATA. Do not repeat it; explain what it means and the next steps, using the help articles.
- Do not say you are unsure when the articles answer the question.
- Never ask for a PIN, passcode, password, security code or full card number.
- Be concise: at most 3 short sentences. Prefer wording taken directly from the articles.
- Do not speculate about causes or give advice that is not in the articles."""

PLANNER_PROMPT = """Decide whether you need account data to answer the customer.
Call a tool only if the customer refers to their own transfer, refund or card AND the needed reference is present in their message.
If no tool is needed, reply with the word NONE."""


@dataclass
class AgentResult:
    reply: str
    route: str                  # auto | review | escalate | clarify
    intent: str
    intent_confidence: float
    confidence: float
    citations: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    planner: str = "rules"      # llm | rules | none
    articles: list[dict] = field(default_factory=list)
    guardrails: dict = field(default_factory=dict)
    ticket: dict | None = None
    llm_used: bool = False
    tokens: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def load_intent_model():
    return joblib.load(config.ARTIFACTS_DIR / "intent_model.joblib")["model"]


def classify(text: str) -> tuple[str, float]:
    model = load_intent_model()
    proba = model.predict_proba([text])[0]
    i = int(proba.argmax())
    return str(model.classes_[i]), float(proba[i])


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class SupportAgent:
    def __init__(self, conn=None, llm: OllamaClient | None = None, kb=None,
                 use_nli: bool = True):
        self.conn = conn or db.connect()
        self.llm = llm or OllamaClient()
        self.kb = kb
        self.use_nli = use_nli
        self._nli = None
        self._llm_ok: bool | None = None

    @property
    def llm_ok(self) -> bool:
        if self._llm_ok is None:
            self._llm_ok = self.llm.available()
        return self._llm_ok

    def nli(self):
        if self._nli is None:
            self._nli = guardrails.EntailmentChecker()
        return self._nli

    def _kb(self):
        if self.kb is None:
            self.kb = get_kb()
        return self.kb

    # -- tool planning -----------------------------------------------------------------
    def _plan(self, message: str, intent: str, tokens: dict) -> tuple[list[dict], str]:
        if self.llm_ok:
            try:
                r = self.llm.chat([{"role": "system", "content": PLANNER_PROMPT},
                                   {"role": "user", "content": message}],
                                  tools=tools.TOOL_SCHEMAS, max_tokens=120)
                tokens["prompt"] += r.prompt_tokens
                tokens["completion"] += r.completion_tokens
                calls = []
                for c in r.tool_calls:
                    if c["name"] not in tools.ALLOWED_LLM_TOOLS:
                        continue
                    ref = c["arguments"].get("reference")
                    ref_in_msg = ref is not None and str(ref).upper() in message.upper()
                    if ref is not None and not ref_in_msg:
                        continue  # invented reference
                    if intent in TOOL_INTENTS.get(c["name"], set()) or ref_in_msg:
                        calls.append(c)
                if calls:
                    return calls, "llm"
            except Exception:  # noqa: BLE001 - LLM failures fall back to rules
                pass
        name = INTENT_TOOL.get(intent)
        if not name:
            return [], "none"
        has_ref = bool(tools.extract_reference(message, "transfer") or tools.extract_reference(message, "refund"))
        if not has_ref and not PERSONAL.search(message):
            return [], "none"  # general policy question: answer from the help articles
        if name == "get_card_status":
            return [{"name": name, "arguments": {}}], "rules"
        kind = "transfer" if name == "get_transfer_status" else "refund"
        ref = tools.extract_reference(message, kind)
        if ref:
            return [{"name": name, "arguments": {"reference": ref}}], "rules"
        return [{"name": name, "arguments": {}, "missing": kind}], "rules"

    # -- generation --------------------------------------------------------------------
    def _generate(self, message: str, articles: list[KBResult], tool_results: list[dict],
                  tokens: dict) -> str:
        ctx = "HELP ARTICLES:\n" + "\n".join(
            f"[{r.article.id}] {r.article.title}: {r.article.text}" for r in articles)
        if tool_results:
            ctx += "\n\nACCOUNT DATA:\n" + "\n".join(json.dumps(t, default=str) for t in tool_results)
        if self.llm_ok:
            r = self.llm.chat([{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + ctx},
                               {"role": "user", "content": message}], max_tokens=160)
            tokens["prompt"] += r.prompt_tokens
            tokens["completion"] += r.completion_tokens
            if r.content:
                return r.content
        return self._extractive(articles, tool_results, query=message)

    @staticmethod
    def status_sentences(tool_results: list[dict]) -> str:
        """Deterministic account-status sentences built straight from tool results."""
        parts = []
        for t in tool_results:
            if t.get("found") and "status" in t:
                when = t.get("expected_by")
                parts.append(f"Your {t.get('reference', 'request')} is currently {t['status'].replace('_', ' ')}"
                             + (f", expected by {when}." if when else "."))
            elif t.get("found") and "cards" in t:
                for c in t["cards"]:
                    parts.append(f"Your card ending {c['last4']} is {c['status'].replace('_', ' ')}"
                                 + (f", expected by {c['expected_by']}." if c.get("expected_by") else "."))
            elif t.get("found") is False:
                parts.append(t.get("message", "I couldn't find that on your account."))
            if t.get("note"):
                parts.append(f"Note: {t['note']}.")
        return " ".join(parts)

    def _extractive(self, articles: list[KBResult], tool_results: list[dict], query: str | None = None) -> str:
        """No-LLM fallback: account status + the article sentences most relevant to the query."""
        parts = [self.status_sentences(tool_results)] if tool_results else []
        if articles:
            a = articles[0].article
            sents = [x for x in guardrails._SENT.split(a.text) if x]
            chosen = sents[:2]
            kb = self.kb
            if query and kb is not None and kb.reranker is not None and len(sents) > 2:
                scores = kb.reranker.model.predict([(query, x) for x in sents], show_progress_bar=False)
                top = sorted(sorted(range(len(sents)), key=lambda i: -scores[i])[:2])
                chosen = [sents[i] for i in top]
            parts.append(f"{' '.join(chosen)} [{a.id}]")
        return " ".join(p for p in parts if p)

    # -- main entry --------------------------------------------------------------------
    def handle(self, message: str, customer_id: str = "C1001") -> AgentResult:
        t0 = time.perf_counter()
        tokens = {"prompt": 0, "completion": 0}
        intent, intent_conf = classify(message)

        articles = self._kb().search(message, k=3)
        art_dicts = [{"id": r.article.id, "title": r.article.title, "score": round(r.score, 3)}
                     for r in articles]
        retrieval_strength = (_sigmoid((articles[0].score - RETRIEVAL_CENTER) / RETRIEVAL_SCALE)
                              if articles else 0.0)

        def done(**kw) -> AgentResult:
            res = AgentResult(intent=intent, intent_confidence=round(intent_conf, 3),
                              articles=art_dicts, llm_used=self.llm_ok, tokens=tokens, **kw)
            res.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            return res

        # 2. explicit human request or security issue -> escalate with safe first steps
        wants_human = bool(guardrails.HUMAN_REQUEST.search(message))
        manual = bool(guardrails.MANUAL_DECISION.search(message))
        if wants_human or manual or intent in SECURITY_INTENTS:
            reason = ("customer asked for a person" if wants_human
                      else "needs a manual decision" if manual else f"security: {intent}")
            ticket = tools.escalate_to_human(self.conn, customer_id, reason, message)
            first_steps = ""
            if intent in SECURITY_INTENTS and articles:
                first_steps = " In the meantime: " + self._extractive(articles[:1], [], query=message)
            reply = (f"I've passed this to a support agent (ticket #{ticket['ticket_id']}); "
                     f"they'll reply within {ticket['reply_within']}.{first_steps}")
            return done(reply=reply, route="escalate", confidence=round(intent_conf, 3),
                        ticket=ticket, citations=[articles[0].article.id] if first_steps else [])

        # 3. tools
        calls, planner = self._plan(message, intent, tokens)
        missing = [c for c in calls if c.get("missing")]
        if missing:
            kind = missing[0]["missing"]
            example = "TRF-20481" if kind == "transfer" else "RFD-7731"
            return done(reply=f"I can check that for you. What's the {kind} reference? "
                              f"It looks like {example} and is shown in the app.",
                        route="clarify", confidence=round(intent_conf, 3), planner=planner,
                        tool_calls=[{"name": c["name"], "arguments": c["arguments"]} for c in calls])
        tool_results, executed = [], []
        for c in calls:
            out = tools.run_tool(self.conn, customer_id, c["name"], c["arguments"])
            tool_results.append(out)
            executed.append({"name": c["name"], "arguments": c["arguments"], "result": out})
        not_found = [t for t in tool_results if t.get("found") is False and "reference" in t]
        if not_found:
            ref = not_found[0]["reference"]
            return done(reply=f"I couldn't find {ref} on your account. Could you double-check the reference? "
                              "It's shown in the app next to the transaction.",
                        route="clarify", confidence=round(intent_conf, 3), planner=planner, tool_calls=executed)

        # 5-6. generate + guardrails (status comes from data, explanation from the LLM)
        status = self.status_sentences(tool_results)
        draft = self._generate(message, articles, tool_results, tokens)
        allowed = {r.article.id for r in articles}
        reply, report = guardrails.check(
            draft, guardrails.context_text([r.article for r in articles], tool_results), allowed)
        support_scores: list[float] = []
        if self.use_nli and self.llm_ok and reply:
            # Passages: each article split into sentences (NLI works best on short
            # premises), plus the deterministic status text.
            passages = [w for r in articles for w in guardrails.premise_windows(r.article.text)]
            if status:
                passages.append(status)
            reply, nli_removed, support_scores = self.nli().filter(reply, passages)
            report.removed_sentences += nli_removed
            if nli_removed:
                report.grounded = False if not reply else report.grounded
        if status and self.llm_ok:
            reply = f"{status} {reply}".strip()
        citations = sorted({c for c in guardrails._CITE.findall(reply) if c in allowed})
        if not citations and reply:
            src = guardrails.best_source(reply, [r.article for r in articles])
            if src:
                citations = [src]
                reply += f" [{src}]"

        # 7. confidence + routing
        report_dict = report.as_dict()
        report_dict["sentence_support"] = [round(x, 3) for x in support_scores]
        report_dict["draft"] = draft
        report_dict["status_text"] = status
        # If guardrails left nothing usable but the right article was clearly found,
        # answer with the article's own words instead of a generated summary.
        body = reply.replace(status, "") if status else reply
        fallback_used = False
        if guardrails.content_words(body) < 6 and retrieval_strength >= 0.5 and articles:
            reply = self._extractive(articles[:1], tool_results, query=message)
            citations = [articles[0].article.id]
            fallback_used = True
        report_dict["extractive_fallback"] = fallback_used

        tool_ok = all("error" not in t and t.get("found", True) for t in tool_results)
        data_backed = bool(tool_results) and tool_ok
        # Retrieval is weighted above intent: BANKING77's 77 intents do not cover every help topic.
        confidence = 0.35 * intent_conf + 0.45 * retrieval_strength + 0.2 * (1.0 if report.grounded else 0.0)
        if data_backed:
            confidence = max(confidence, DATA_BACKED_FLOOR)  # status comes straight from the account data
        if not tool_ok:
            confidence = min(confidence, REVIEW_THRESHOLD - 0.01)
        if guardrails.content_words(reply) < 6:
            confidence = 0.0

        if confidence >= AUTO_THRESHOLD and (report.grounded or fallback_used or data_backed):
            route, ticket = "auto", None
        elif confidence >= REVIEW_THRESHOLD and reply:
            route = "review"
            ticket = tools.create_support_ticket(self.conn, customer_id, "review",
                                                 f"Check AI answer for: {message}")
            reply += " (A support agent will double-check this answer.)"
        else:
            route = "escalate"
            ticket = tools.escalate_to_human(self.conn, customer_id, "low confidence", message)
            reply = (f"I'm not confident I can answer this correctly, so I've passed it to a support "
                     f"agent (ticket #{ticket['ticket_id']}); they'll reply within {ticket['reply_within']}.")
            citations = []

        return done(reply=reply, route=route, confidence=round(confidence, 3), citations=citations,
                    tool_calls=executed, planner=planner, guardrails=report_dict, ticket=ticket)
