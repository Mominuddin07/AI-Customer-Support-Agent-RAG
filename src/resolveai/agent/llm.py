"""Minimal client for a local LLM served by Ollama (free, runs on the Mac).

If Ollama is not running, `available()` returns False and the agent falls back
to an extractive answer, so the API and tests still work without it.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from resolveai import config


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


class OllamaClient:
    def __init__(self, model: str = config.LLM_MODEL, url: str = config.OLLAMA_URL,
                 timeout: float = 120.0):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(f"{self.url}{path}", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def available(self) -> bool:
        try:
            tags = json.loads(urllib.request.urlopen(f"{self.url}/api/tags", timeout=2).read())
            return any(m.get("name", "").startswith(self.model) for m in tags.get("models", []))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.0, max_tokens: int = 400) -> LLMResponse:
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature, "num_predict": max_tokens, "seed": 7}}
        if tools:
            payload["tools"] = tools
        t0 = time.perf_counter()
        data = self._post("/api/chat", payload)
        msg = data.get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            calls.append({"name": fn.get("name"), "arguments": args})
        return LLMResponse(content=(msg.get("content") or "").strip(), tool_calls=calls,
                           prompt_tokens=data.get("prompt_eval_count", 0),
                           completion_tokens=data.get("eval_count", 0),
                           seconds=time.perf_counter() - t0)
