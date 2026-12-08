"""Run the held-out scenarios once with the full agent and save the results."""

from __future__ import annotations

import json
import logging

from resolveai import config
from resolveai.agent import guardrails
from resolveai.evaluation import run_eval
from resolveai.evaluation.holdout import HOLDOUT


def run() -> dict:
    run_eval.SCENARIOS[:] = HOLDOUT  # evaluate() iterates this list
    nli = guardrails.EntailmentChecker()
    out = {"llm": config.LLM_MODEL, "scenarios": len(HOLDOUT), "full_agent": run_eval.evaluate(True, nli)}
    (config.REPORTS_DIR / "agent_eval_holdout.json").write_text(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "sentence_transformers", "huggingface_hub", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    run()
