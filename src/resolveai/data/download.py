"""Download the public datasets (cached under data/raw).

* BANKING77 (PolyAI): 13,083 banking queries labelled with 77 intents.
* FiQA (BEIR): 57,638 financial Q&A passages, 648 test queries with relevance labels.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import pandas as pd

from resolveai import config

log = logging.getLogger(__name__)


def _fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "resolveai-dataset-fetch"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        dest.write_bytes(resp.read())
    return dest


def banking77() -> dict[str, pd.DataFrame]:
    out = {}
    for split, url in config.BANKING77_URLS.items():
        path = _fetch(url, config.RAW_DIR / "banking77" / f"{split}.csv")
        df = pd.read_csv(path)
        df.columns = ["text", "intent"]
        out[split] = df
    return out


def fiqa() -> dict[str, pd.DataFrame]:
    corpus = pd.read_parquet(_fetch(config.FIQA_URLS["corpus"],
                                    config.RAW_DIR / "fiqa" / "corpus.parquet"))
    queries = pd.read_parquet(_fetch(config.FIQA_URLS["queries"],
                                     config.RAW_DIR / "fiqa" / "queries.parquet"))
    qrels = pd.read_csv(_fetch(config.FIQA_URLS["qrels_test"],
                               config.RAW_DIR / "fiqa" / "qrels_test.tsv"), sep="\t")
    corpus = corpus.rename(columns={"_id": "doc_id"})
    queries = queries.rename(columns={"_id": "query_id"})
    qrels = qrels.rename(columns={"query-id": "query_id", "corpus-id": "doc_id"})
    for df, col in ((corpus, "doc_id"), (queries, "query_id"), (qrels, "query_id"),
                    (qrels, "doc_id")):
        df[col] = df[col].astype(str)
    return {"corpus": corpus, "queries": queries, "qrels": qrels}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config.ensure_dirs()
    b = banking77()
    f = fiqa()
    print({k: v.shape for k, v in b.items()}, {k: v.shape for k, v in f.items()})
