"""Paths, model names and settings. Override with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("RESOLVEAI_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
KB_DIR = ROOT / "knowledge_base"

# Public data sources.
BANKING77_URLS = {
    "train": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "test": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
}
FIQA_BASE = "https://huggingface.co/datasets/BeIR"
FIQA_URLS = {
    "corpus": f"{FIQA_BASE}/fiqa/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries": f"{FIQA_BASE}/fiqa/resolve/main/queries/queries-00000-of-00001.parquet",
    "qrels_test": f"{FIQA_BASE}/fiqa-qrels/resolve/main/test.tsv",
    "qrels_dev": f"{FIQA_BASE}/fiqa-qrels/resolve/main/dev.tsv",
}

# Small open-source models (downloaded from Hugging Face on first use).
EMBED_MODEL = os.getenv("RESOLVEAI_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
INTENT_EMBED_MODEL = os.getenv("RESOLVEAI_INTENT_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RESOLVEAI_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
NLI_MODEL = os.getenv("RESOLVEAI_NLI_MODEL", "cross-encoder/nli-deberta-v3-small")

# Local LLM served by Ollama (free, runs on the Mac).
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("RESOLVEAI_LLM", "llama3.2:3b")

RANDOM_STATE = 42


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, ARTIFACTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
