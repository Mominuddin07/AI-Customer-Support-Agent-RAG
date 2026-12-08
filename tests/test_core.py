"""Fast tests: no model downloads and no LLM needed."""

from __future__ import annotations

import pytest

from resolveai.agent import db, guardrails, tools
from resolveai.kb.store import load_articles
from resolveai.retrieval.benchmark import evaluate
from resolveai.retrieval.search import Hit, rrf_fuse, tokenize

# --- knowledge base ---------------------------------------------------------------------


def test_articles_load_with_unique_ids():
    arts = load_articles()
    assert len(arts) >= 30
    assert len({a.id for a in arts}) == len(arts)
    assert all(a.text and a.title for a in arts)


def test_kb_marks_bank_as_fictional():
    from resolveai import config
    for path in config.KB_DIR.glob("*.md"):
        assert "FICTIONAL" in path.read_text().splitlines()[0]


# --- retrieval utilities ----------------------------------------------------------------


def test_tokenize_drops_stopwords():
    assert tokenize("Where is my refund for the order?") == ["refund", "order"]


def test_rrf_rewards_agreement():
    a = [Hit("x", 1), Hit("y", 1), Hit("z", 1)]
    b = [Hit("y", 1), Hit("x", 1), Hit("w", 1)]
    fused = [h.doc_id for h in rrf_fuse([a, b])]
    assert set(fused[:2]) == {"x", "y"} and fused[-1] in {"z", "w"}


def test_ranking_metrics():
    qrels = {"q1": {"d1"}, "q2": {"d9"}}
    runs = {"q1": ["d1", "d2"], "q2": ["d2", "d3"]}
    m = evaluate(runs, qrels)
    assert m["recall@10"] == 0.5 and m["mrr@10"] == 0.5 and 0 < m["ndcg@10"] <= 0.5


# --- tools ------------------------------------------------------------------------------


@pytest.fixture()
def conn():
    return db.memory_db()


def test_reference_extraction():
    assert tools.extract_reference("ref trf-20481 please", "transfer") == "TRF-20481"
    assert tools.extract_reference("no ref here", "refund") is None


def test_transfer_lookup_is_scoped_to_customer(conn):
    assert tools.get_transfer_status(conn, "C1001", "TRF-20481")["status"] == "pending"
    assert tools.get_transfer_status(conn, "C1002", "TRF-20481")["found"] is False


def test_run_tool_rejects_unknown_and_invalid(conn):
    assert "error" in tools.run_tool(conn, "C1001", "delete_account", {})
    assert "error" in tools.run_tool(conn, "C1001", "get_transfer_status", {"reference": "abc"})


def test_escalation_marks_security_urgent(conn):
    t = tools.escalate_to_human(conn, "C1001", "security: compromised_card", "card stolen")
    assert t["priority"] == "urgent" and t["reply_within"] == "1 hour"


# --- guardrails -------------------------------------------------------------------------


def test_unsupported_numbers_are_removed():
    ctx = "Domestic wire transfers cost USD 15. ACH takes 1 to 3 business days."
    ans = "A wire costs USD 15 [transfer-fees]. Your refund arrives in 2 days."
    cleaned, rep = guardrails.check(ans, ctx, {"transfer-fees"})
    assert "USD 15" in cleaned and "2 days" not in cleaned
    assert not rep.grounded and rep.unsupported_facts


def test_invalid_citations_are_stripped():
    cleaned, rep = guardrails.check("Fees are listed online [made-up].", "Fees are listed online.", {"real"})
    assert "[made-up]" not in cleaned and rep.invalid_citations == ["made-up"]


def test_never_ask_for_pin():
    _, rep = guardrails.check("Please tell me your PIN so I can check.", "", set())
    assert rep.forbidden_request and not rep.grounded


@pytest.mark.parametrize("msg", ["Can I talk to a real person", "I want to speak to a human agent"])
def test_human_request_detected(msg):
    assert guardrails.HUMAN_REQUEST.search(msg)


def test_best_source_picks_overlapping_article():
    arts = load_articles()
    src = guardrails.best_source("Domestic wire transfers cost USD 15 and ACH transfers are free.", arts)
    assert src == "transfer-fees"


@pytest.mark.parametrize("msg,expected", [
    ("Can you waive the wire transfer fee?", True),
    ("I'd like compensation for the delay", True),
    ("How much is a wire transfer?", False),
])
def test_manual_decision_requests(msg, expected):
    assert bool(guardrails.MANUAL_DECISION.search(msg)) is expected


def test_premise_windows_include_pairs():
    w = guardrails.premise_windows("One fact. Two fact. Three fact.")
    assert "One fact." in w and "One fact. Two fact." in w and len(w) == 5


def test_connect_me_counts_as_human_request():
    assert guardrails.HUMAN_REQUEST.search("Please connect me with someone from support")
