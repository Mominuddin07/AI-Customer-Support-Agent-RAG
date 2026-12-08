"""Tune the hybrid fusion weight on FiQA *dev* queries, then score it once on *test*.

Equal-weight RRF underperformed dense retrieval on FiQA because BM25 is much
weaker there. Here the BM25 weight w (dense weight 1) is chosen on the 500 dev
queries and the chosen setting is evaluated on the 648 test queries.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from resolveai import config
from resolveai.data import download
from resolveai.data.download import _fetch
from resolveai.retrieval.benchmark import evaluate
from resolveai.retrieval.search import BM25Index, DenseIndex, rrf_fuse

log = logging.getLogger(__name__)
GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def _qrels(df: pd.DataFrame) -> dict[str, set[str]]:
    df = df.rename(columns={"query-id": "query_id", "corpus-id": "doc_id"}).astype(str)
    return df.groupby("query_id")["doc_id"].apply(set).to_dict()


def run() -> dict:
    data = download.fiqa()
    corpus, queries = data["corpus"], data["queries"]
    texts = (corpus["title"].fillna("") + " " + corpus["text"].fillna("")).str.strip().tolist()
    ids = corpus["doc_id"].tolist()
    dev = _qrels(pd.read_csv(_fetch(config.FIQA_URLS["qrels_dev"], config.RAW_DIR / "fiqa" / "qrels_dev.tsv"),
                             sep="\t"))
    test = _qrels(data["qrels"].rename(columns={"query_id": "query-id", "doc_id": "corpus-id"}))
    qtext = queries.set_index("query_id")["text"].to_dict()

    bm25 = BM25Index(ids, texts)
    dense = DenseIndex().build(ids, texts, cache=config.ARTIFACTS_DIR / "fiqa_bge_small.npy")

    def runs_for(qrels):
        qids = [q for q in qrels if q in qtext]
        b = {q: bm25.search(qtext[q], 100) for q in qids}
        d = dict(zip(qids, dense.search_vectors(dense.encode_queries([qtext[q] for q in qids]), 100)))
        return qids, b, d

    qids, b, d = runs_for(dev)
    dev_scores = {}
    for w in GRID:
        fused = {q: [h.doc_id for h in rrf_fuse([b[q], d[q]], weights=[w, 1.0])] for q in qids}
        dev_scores[w] = evaluate(fused, {q: dev[q] for q in qids})["ndcg@10"]
        log.info("dev  w_bm25=%.2f  nDCG@10=%.4f", w, dev_scores[w])
    best_w = max(dev_scores, key=dev_scores.get)

    qids, b, d = runs_for(test)
    fused = {q: [h.doc_id for h in rrf_fuse([b[q], d[q]], weights=[best_w, 1.0])] for q in qids}
    test_metrics = evaluate(fused, {q: test[q] for q in qids})
    log.info("test w_bm25=%.2f  %s", best_w, test_metrics)
    out = {"dev_queries": len(dev), "grid": dev_scores, "best_bm25_weight": best_w,
           "test": test_metrics}
    (config.REPORTS_DIR / "fusion_tuning.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    run()
