"""Tools the agent can call. Each returns a JSON-serialisable dict.

The schemas below are passed to the LLM for tool calling; `run_tool` validates
and executes a call, so a malformed or invented call can never reach the DB.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from resolveai.agent import db

REF_PATTERNS = {
    "transfer": re.compile(r"\bTRF-\d{5}\b", re.I),
    "refund": re.compile(r"\bRFD-\d{4}\b", re.I),
}


def extract_reference(text: str, kind: str) -> str | None:
    m = REF_PATTERNS[kind].search(text)
    return m.group(0).upper() if m else None


def _row(conn: sqlite3.Connection, sql: str, *args) -> dict | None:
    r = conn.execute(sql, args).fetchone()
    return dict(r) if r else None


def get_transfer_status(conn, customer_id: str, reference: str) -> dict:
    r = _row(conn, "SELECT * FROM transfers WHERE reference=? AND customer_id=?",
             reference.upper(), customer_id)
    if not r:
        return {"found": False, "reference": reference,
                "message": "No transfer with that reference on this customer's account."}
    return {"found": True, **r}


def get_refund_status(conn, customer_id: str, reference: str) -> dict:
    r = _row(conn, "SELECT * FROM refunds WHERE reference=? AND customer_id=?",
             reference.upper(), customer_id)
    if not r:
        return {"found": False, "reference": reference,
                "message": "No refund with that reference on this customer's account."}
    return {"found": True, **r}


def get_card_status(conn, customer_id: str) -> dict:
    rows = [dict(r) for r in conn.execute(
        "SELECT card_id, last4, status, dispatched_on, expected_by FROM cards WHERE customer_id=?",
        (customer_id,))]
    return {"found": bool(rows), "cards": rows}


def create_support_ticket(conn, customer_id: str, category: str, summary: str,
                          priority: str = "normal") -> dict:
    cur = conn.execute(
        "INSERT INTO tickets (customer_id, category, summary, priority, status, created_on) "
        "VALUES (?,?,?,?,?,?)",
        (customer_id, category, summary[:500], priority, "open", db.TODAY.isoformat()))
    conn.commit()
    return {"ticket_id": cur.lastrowid, "status": "open", "priority": priority}


def escalate_to_human(conn, customer_id: str, reason: str, summary: str) -> dict:
    urgent = any(w in reason.lower() for w in ("fraud", "security", "compromised", "stolen"))
    t = create_support_ticket(conn, customer_id, "escalation", f"{reason}: {summary}",
                              "urgent" if urgent else "normal")
    return {**t, "escalated": True, "reply_within": "1 hour" if urgent else "4 business hours"}


TOOLS: dict[str, Any] = {
    "get_transfer_status": get_transfer_status,
    "get_refund_status": get_refund_status,
    "get_card_status": get_card_status,
    "create_support_ticket": create_support_ticket,
    "escalate_to_human": escalate_to_human,
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_transfer_status",
        "description": "Look up the status of one of the customer's transfers by reference (TRF-12345).",
        "parameters": {"type": "object", "properties": {
            "reference": {"type": "string", "description": "Transfer reference like TRF-20481"}},
            "required": ["reference"]}}},
    {"type": "function", "function": {
        "name": "get_refund_status",
        "description": "Look up a refund the bank knows about by refund reference (RFD-1234).",
        "parameters": {"type": "object", "properties": {
            "reference": {"type": "string", "description": "Refund reference like RFD-7731"}},
            "required": ["reference"]}}},
    {"type": "function", "function": {
        "name": "get_card_status",
        "description": "Get the status and delivery dates of the customer's cards.",
        "parameters": {"type": "object", "properties": {}}}},
]
ALLOWED_LLM_TOOLS = {s["function"]["name"] for s in TOOL_SCHEMAS}


def run_tool(conn, customer_id: str, name: str, args: dict) -> dict:
    """Validate and execute a tool call. Unknown tools or bad args return an error dict."""
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}"}
    args = dict(args or {})
    if "reference" in args:
        kind = "transfer" if name == "get_transfer_status" else "refund"
        ref = extract_reference(str(args["reference"]), kind)
        if not ref:
            return {"error": f"invalid {kind} reference {args['reference']!r}"}
        args["reference"] = ref
    try:
        return TOOLS[name](conn, customer_id, **args)
    except TypeError as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
