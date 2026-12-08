"""Mock account database (SQLite) for the agent's tools.

Entirely synthetic: invented customers, cards, transfers, refunds and tickets
for the fictional ResolveBank. Generated deterministically so tests and demos
are reproducible.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

from resolveai import config

DB_PATH = config.DATA_DIR / "resolvebank_demo.db"
TODAY = date(2026, 11, 20)  # fixed "today" for the demo data

SCHEMA = """
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, name TEXT, verified INTEGER);
CREATE TABLE cards (card_id TEXT PRIMARY KEY, customer_id TEXT, last4 TEXT, status TEXT,
                    ordered_on TEXT, dispatched_on TEXT, expected_by TEXT);
CREATE TABLE transfers (reference TEXT PRIMARY KEY, customer_id TEXT, amount REAL, currency TEXT,
                        kind TEXT, status TEXT, created_on TEXT, expected_by TEXT, note TEXT);
CREATE TABLE refunds (reference TEXT PRIMARY KEY, customer_id TEXT, merchant TEXT, amount REAL,
                      status TEXT, merchant_processed_on TEXT, expected_by TEXT);
CREATE TABLE tickets (ticket_id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, category TEXT,
                      summary TEXT, priority TEXT, status TEXT, created_on TEXT);
"""


def _d(days: int) -> str:
    return (TODAY + timedelta(days=days)).isoformat()


def seed(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO customers VALUES (?,?,?)", [
        ("C1001", "Demo Customer A", 1), ("C1002", "Demo Customer B", 1),
        ("C1003", "Demo Customer C", 0),
    ])
    conn.executemany("INSERT INTO cards VALUES (?,?,?,?,?,?,?)", [
        ("CARD-01", "C1001", "4821", "active", _d(-40), _d(-38), _d(-33)),
        ("CARD-02", "C1002", "7310", "in_transit", _d(-4), _d(-3), _d(3)),
        ("CARD-03", "C1003", "1194", "frozen", _d(-200), _d(-198), _d(-193)),
    ])
    conn.executemany("INSERT INTO transfers VALUES (?,?,?,?,?,?,?,?,?)", [
        ("TRF-20481", "C1001", 250.00, "USD", "ach", "pending", _d(-1), _d(1), ""),
        ("TRF-20482", "C1001", 1200.00, "USD", "wire", "completed", _d(-2), _d(-2), ""),
        ("TRF-20483", "C1002", 80.00, "USD", "internal", "completed", _d(0), _d(0), ""),
        ("TRF-20484", "C1002", 3000.00, "EUR", "international", "held_for_review", _d(-1), _d(2),
         "security review; customer may be asked for the purpose of payment"),
        ("TRF-20485", "C1003", 40.00, "USD", "ach", "failed", _d(-3), _d(-1),
         "account number did not match the receiving bank"),
    ])
    conn.executemany("INSERT INTO refunds VALUES (?,?,?,?,?,?,?)", [
        ("RFD-7731", "C1001", "Example Electronics", 129.99, "processing", _d(-3), _d(5)),
        ("RFD-7732", "C1002", "Sample Airlines", 410.00, "completed", _d(-12), _d(-4)),
        ("RFD-7733", "C1001", "Demo Fashion", 35.50, "awaiting_merchant", None, None),
    ])
    conn.commit()


def connect(path: Path = DB_PATH, fresh: bool = False) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fresh and path.exists():
        path.unlink()
    new = not path.exists()
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if new:
        seed(conn)
    return conn


def memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    seed(conn)
    return conn
