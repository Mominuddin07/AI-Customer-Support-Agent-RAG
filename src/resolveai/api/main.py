"""ResolveAI REST API + chat UI.

    uvicorn resolveai.api.main:app --port 8100
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from resolveai import config
from resolveai.agent.agent import SupportAgent

app = FastAPI(title="ResolveAI", version="0.1.0",
              description="Agentic customer-support assistant for a fictional bank (demo).")
_agent: SupportAgent | None = None
_lock = threading.Lock()  # the SQLite connection and models are shared


def agent() -> SupportAgent:
    global _agent
    if _agent is None:
        _agent = SupportAgent()
    return _agent


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000,
                         examples=["Where is my refund RFD-7731?"])
    customer_id: str = Field("C1001", pattern=r"^C\d{4}$", description="Demo customers: C1001-C1003")


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    a = agent()
    return {"status": "ok", "llm": config.LLM_MODEL, "llm_available": a.llm_ok,
            "intent_model": (config.ARTIFACTS_DIR / "intent_model.joblib").exists()}


@app.post("/chat")
def chat(body: ChatIn) -> dict:
    with _lock:
        result = agent().handle(body.message, body.customer_id)
    out = result.as_dict()
    out["guardrails"] = {k: v for k, v in out["guardrails"].items() if k not in ("draft",)}
    return out


@app.get("/metrics")
def metrics() -> dict:
    out = {}
    for name in ("intent_metrics", "retrieval_metrics", "agent_eval"):
        p = config.REPORTS_DIR / f"{name}.json"
        if p.exists():
            data = json.loads(p.read_text())
            if name == "agent_eval":
                data = {k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v)
                        for k, v in data.items()}
            out[name] = data
    return out
