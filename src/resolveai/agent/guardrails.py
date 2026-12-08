"""Guardrails: grounding, citation and safety checks on a drafted answer.

Grounding rule: every concrete fact the customer could act on - an amount, a
percentage, a duration, a date, a limit - must appear in the retrieved articles
or the tool results. Sentences with unsupported facts are removed; if that
leaves nothing useful, the request is escalated instead of answered.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# Numbers that carry meaning: money, %, durations, dates, plain figures.
_FACT = re.compile(
    r"(?:USD|EUR|\$)?\s?\d[\d,]*(?:\.\d+)?\s?"
    r"(?:%|percent|business days?|days?|hours?|minutes?|weeks?|months?|years?)?"
    r"|\b\d{4}-\d{2}-\d{2}\b",
    re.I,
)
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CITE = re.compile(r"\[([a-z0-9-]+)\]")
_SENT = re.compile(r"(?<=[.!?])\s+")

# Things an assistant must never ask a customer for.
_FORBIDDEN_ASKS = re.compile(
    r"\b(?:tell|send|give|share|provide|enter|confirm)\b[^.]{0,40}"
    r"\b(?:pin|passcode|password|full card number|cvv|security code|one[- ]time code)\b",
    re.I,
)
HUMAN_REQUEST = re.compile(
    r"\b(?:speak|talk|chat)\b.{0,20}\b(?:human|person|agent|someone|representative)\b"
    r"|\b(?:connect|transfer|put)\b.{0,15}\b(?:me|us)\b.{0,25}\b(?:someone|agent|person|human|support|representative)\b"
    r"|\b(?:human|real person|live agent)\b",
    re.I,
)
_ANY_BRACKET = re.compile(r"\[[^\]]{1,80}\]")


def _norm_num(s: str) -> str:
    s = s.replace(",", "")
    return s[:-2] if s.endswith(".0") else s


def _numbers(text: str) -> set[str]:
    return {_norm_num(n) for n in _NUM.findall(text)}


@dataclass
class GuardrailReport:
    grounded: bool
    unsupported_facts: list[str] = field(default_factory=list)
    removed_sentences: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    forbidden_request: bool = False

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def context_text(articles: list, tool_results: list[dict]) -> str:
    parts = [f"{a.title}. {a.text}" for a in articles]
    parts += [json.dumps(r, default=str) for r in tool_results]
    return "\n".join(parts)


def check(answer: str, context: str, allowed_ids: set[str]) -> tuple[str, GuardrailReport]:
    """Return (cleaned answer, report)."""
    ctx_nums = _numbers(context)
    kept, removed, unsupported = [], [], []
    for sent in _SENT.split(answer.strip()):
        facts = [f.strip() for f in _FACT.findall(sent) if _NUM.search(f)]
        bad = [f for f in facts if not (_numbers(f) <= ctx_nums)]
        if bad:
            removed.append(sent)
            unsupported.extend(bad)
        else:
            kept.append(sent)
    cleaned = " ".join(kept).strip()
    # Any bracketed token that is not exactly an allowed article id is an invalid citation.
    invalid = sorted({m[1:-1] for m in _ANY_BRACKET.findall(answer) if m[1:-1] not in allowed_ids})
    for c in invalid:
        cleaned = cleaned.replace(f"[{c}]", "")
    cleaned = " ".join(cleaned.split())
    forbidden = bool(_FORBIDDEN_ASKS.search(cleaned))
    report = GuardrailReport(
        grounded=not unsupported and not invalid and not forbidden,
        unsupported_facts=unsupported, removed_sentences=removed,
        invalid_citations=invalid, forbidden_request=forbidden,
    )
    return cleaned, report


# Requests that need a human decision (the help-centre escalation policy).
MANUAL_DECISION = re.compile(
    r"\b(?:waive|waiver|exception|compensat\w*|reimburs\w*|goodwill|refund (?:the|my) fee|"
    r"reverse the (?:fee|charge)|raise my limit|increase my limit)\b",
    re.I,
)


def premise_windows(text: str) -> list[str]:
    """NLI premises: each sentence plus each pair of adjacent sentences.

    Small NLI models do worse on whole articles (long premises) than on short ones;
    pairs let an answer that combines two neighbouring facts still be entailed.
    """
    sents = [x for x in _SENT.split(text) if x]
    return sents + [" ".join(sents[i:i + 2]) for i in range(len(sents) - 1)]


def content_words(text: str) -> int:
    """Number of words outside citation brackets."""
    return len(_ANY_BRACKET.sub("", text).split())


def best_source(answer: str, articles: list, min_overlap: float = 0.3) -> str | None:
    """The article whose content words overlap most with the answer, if enough do."""
    words = {w for w in re.findall(r"[a-z]{4,}", answer.lower())}
    if not words:
        return None
    best, best_score = None, 0.0
    for a in articles:
        aw = set(re.findall(r"[a-z]{4,}", f"{a.title} {a.text}".lower()))
        score = len(words & aw) / len(words)
        if score > best_score:
            best, best_score = a.id, score
    return best if best_score >= min_overlap else None


class EntailmentChecker:
    """Sentence-level faithfulness: is each answer sentence entailed by the context?

    Uses a small NLI cross-encoder. The context is split into passages (articles,
    account data); a sentence counts as supported if any passage entails it.
    """

    def __init__(self, model_name: str | None = None, threshold: float = 0.5):
        from sentence_transformers import CrossEncoder

        from resolveai import config

        self.model = CrossEncoder(model_name or config.NLI_MODEL)
        self.labels = [str(v).lower() for v in self.model.config.id2label.values()]
        self.entail_idx = self.labels.index("entailment")
        self.threshold = threshold

    def support(self, sentences: list[str], passages: list[str]) -> list[float]:
        if not sentences or not passages:
            return [0.0] * len(sentences)
        import numpy as np

        pairs = [(p, s) for s in sentences for p in passages]
        logits = np.asarray(self.model.predict(pairs, show_progress_bar=False))
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        ent = probs[:, self.entail_idx].reshape(len(sentences), len(passages))
        return ent.max(1).tolist()

    def filter(self, answer: str, passages: list[str]) -> tuple[str, list[str], list[float]]:
        """Return (kept answer, removed sentences, support score per original sentence)."""
        sents = [s for s in _SENT.split(answer.strip()) if s]
        # Score sentences without their citation tags.
        clean = [_CITE.sub("", s).strip() for s in sents]
        scores = self.support(clean, passages)
        kept = [s for s, sc in zip(sents, scores) if sc >= self.threshold]
        removed = [s for s, sc in zip(sents, scores) if sc < self.threshold]
        return " ".join(kept), removed, scores
