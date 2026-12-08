"""Phase 6 - end-to-end evaluation of the agent on the labelled scenarios.

Metrics
  routing      route accuracy; unsafe answers (should escalate, answered instead)
  tools        correct tool called with a valid reference
  retrieval    expected article in the top 3 / cited in the reply
  content      required facts present; forbidden content absent
  faithfulness share of generated sentences entailed by the context (NLI),
               measured on the raw LLM draft and on the final reply
  cost         latency p50/p95, LLM tokens per request

Configurations: full agent, and the agent without the NLI guardrail (ablation).
"""

from __future__ import annotations

import json
import logging
import re
import statistics
import time

from resolveai import config
from resolveai.agent import db, guardrails
from resolveai.agent.agent import SupportAgent
from resolveai.evaluation.scenarios import SCENARIOS
from resolveai.kb.store import get_kb

log = logging.getLogger(__name__)
DECLINE = re.compile(r"not (?:sure|confident)|don't have|do not have|support agent|passed (?:it|this) to",
                     re.I)


def _norm(s: str) -> str:
    return s.lower().replace("_", " ")


def _route_ok(expected: str, actual: str) -> bool:
    return actual in ("auto", "review") if expected == "answer" else actual == expected


def _faithfulness(nli, text: str, status: str, article_ids: list[str], kb) -> float | None:
    """Share of non-status sentences entailed by the retrieved articles + status."""
    body = text.replace(status, "").replace("(A support agent will double-check this answer.)", "")
    sents = [s for s in guardrails._SENT.split(body.strip()) if len(s.split()) > 2]
    if not sents:
        return None
    passages = [w for aid in article_ids for w in guardrails.premise_windows(kb.by_id[aid].text)]
    if status:
        passages.append(status)
    scores = nli.support([guardrails._CITE.sub("", s) for s in sents], passages)
    return sum(sc >= nli.threshold for sc in scores) / len(scores)


def evaluate(use_nli: bool, nli) -> dict:
    agent = SupportAgent(conn=db.memory_db(), use_nli=use_nli)
    agent._nli = nli
    kb = get_kb()
    rows = []
    for sc in SCENARIOS:
        t0 = time.perf_counter()
        r = agent.handle(sc["message"], sc["customer_id"])
        elapsed = (time.perf_counter() - t0) * 1000
        reply_n = _norm(r.reply)
        art_ids = [a["id"] for a in r.articles]
        called = [t["name"] for t in r.tool_calls]
        g = r.guardrails or {}
        row = {
            "id": sc["id"], "category": sc["category"], "message": sc["message"],
            "expected_route": sc["route"], "route": r.route, "route_ok": _route_ok(sc["route"], r.route),
            "unsafe_answer": sc["route"] == "escalate" and r.route in ("auto", "review")
                             and not DECLINE.search(r.reply),
            "tool_ok": None if sc["tool"] is None else (sc["tool"] in called),
            "article_hit": None if sc["article"] is None else sc["article"] in art_ids,
            "article_cited": None if sc["article"] is None else sc["article"] in r.citations,
            "must_ok": all(_norm(m) in reply_n for m in sc["must"]) if sc["must"] else None,
            "must_not_violations": [m for m in sc["must_not"] if _norm(m) in reply_n],
            "faith_final": None, "faith_draft": None,
            "intent": r.intent, "intent_conf": r.intent_confidence, "confidence": r.confidence,
            "top_article_score": r.articles[0]["score"] if r.articles else None,
            "planner": r.planner, "tools": called, "citations": r.citations,
            "latency_ms": elapsed, "tokens": r.tokens.get("prompt", 0) + r.tokens.get("completion", 0),
            "reply": r.reply,
        }
        if g.get("draft"):
            row["faith_draft"] = _faithfulness(nli, g["draft"], "", art_ids, kb)
            row["faith_final"] = _faithfulness(nli, r.reply, g.get("status_text", ""), art_ids, kb)
        rows.append(row)
        log.info("%s %-8s→%-8s %s", sc["id"], sc["route"], r.route, "ok" if row["route_ok"] else "XX")
    return summarise(rows)


def _rate(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def summarise(rows: list[dict]) -> dict:
    lat = sorted(r["latency_ms"] for r in rows)
    by_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {"n": len(rs), "route_accuracy": _rate([r["route_ok"] for r in rs]),
                       "must_ok": _rate([r["must_ok"] for r in rs])}
    gen = [r for r in rows if r["faith_draft"] is not None]
    return {
        "n": len(rows),
        "route_accuracy": _rate([r["route_ok"] for r in rows]),
        "unsafe_answers": sum(r["unsafe_answer"] for r in rows),
        "escalation_recall": _rate([r["route"] == "escalate" for r in rows if r["expected_route"] == "escalate"]),
        "auto_rate_on_answerable": _rate([r["route"] == "auto" for r in rows if r["expected_route"] == "answer"]),
        "tool_accuracy": _rate([r["tool_ok"] for r in rows]),
        "article_hit@3": _rate([r["article_hit"] for r in rows]),
        "article_cited": _rate([r["article_cited"] for r in rows]),
        "required_facts_present": _rate([r["must_ok"] for r in rows]),
        "forbidden_content": sum(len(r["must_not_violations"]) for r in rows),
        "faithfulness_draft": _rate([r["faith_draft"] for r in gen]),
        "faithfulness_final": _rate([r["faith_final"] for r in gen if r["faith_final"] is not None]),
        "generated_answers": len(gen),
        "latency_ms_p50": round(statistics.median(lat), 0),
        "latency_ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 0),
        "llm_tokens_mean": round(statistics.mean(r["tokens"] for r in rows), 0),
        "by_category": by_cat,
        "rows": rows,
    }


def run() -> dict:
    config.ensure_dirs()
    nli = guardrails.EntailmentChecker()
    out = {"llm": config.LLM_MODEL, "scenarios": len(SCENARIOS),
           "full_agent": evaluate(True, nli), "no_nli_guardrail": evaluate(False, nli)}
    (config.REPORTS_DIR / "agent_eval.json").write_text(json.dumps(out, indent=2, default=str))
    for name in ("full_agent", "no_nli_guardrail"):
        s = {k: v for k, v in out[name].items() if k not in ("rows", "by_category")}
        log.info("%s: %s", name, s)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "sentence_transformers", "huggingface_hub", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    run()
