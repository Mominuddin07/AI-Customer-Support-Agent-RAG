"""Phase 2 - retrieval benchmark on FiQA (BEIR): 57,638 passages, 648 test queries.

Compares BM25, dense (bge-small), hybrid (RRF), and hybrid + cross-encoder rerank
on Recall@5, Recall@10, MRR@10 and nDCG@10, plus per-query latency.
"""

from __future__ import annotations

import json
import logging
import math
import time

import numpy as np

from resolveai import config
from resolveai.data import download
from resolveai.retrieval.search import BM25Index, DenseIndex, Hit, Reranker, rrf_fuse

log = logging.getLogger(__name__)
CANDIDATES = 100   # per first-stage retriever
RERANK_DEPTH = 50  # hybrid candidates passed to the cross-encoder


def evaluate(runs: dict[str, list[str]], qrels: dict[str, set[str]]) -> dict:
    """runs: query_id -> ranked doc_ids. Binary relevance (FiQA labels are all 1)."""
    r5, r10, mrr, ndcg = [], [], [], []
    for qid, rel in qrels.items():
        ranked = runs.get(qid, [])
        top10 = ranked[:10]
        r5.append(len(rel & set(ranked[:5])) / len(rel))
        r10.append(len(rel & set(top10)) / len(rel))
        rr = next((1 / (i + 1) for i, d in enumerate(top10) if d in rel), 0.0)
        mrr.append(rr)
        dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(top10) if d in rel)
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), 10)))
        ndcg.append(dcg / idcg)
    return {"recall@5": float(np.mean(r5)), "recall@10": float(np.mean(r10)),
            "mrr@10": float(np.mean(mrr)), "ndcg@10": float(np.mean(ndcg)), "queries": len(qrels)}


def run() -> dict:
    config.ensure_dirs()
    data = download.fiqa()
    corpus, queries, qrels_df = data["corpus"], data["queries"], data["qrels"]
    texts = (corpus["title"].fillna("") + " " + corpus["text"].fillna("")).str.strip()
    doc_ids = corpus["doc_id"].tolist()
    text_by_id = dict(zip(doc_ids, texts))
    qrels = qrels_df[qrels_df["score"] > 0].groupby("query_id")["doc_id"].apply(set).to_dict()
    test_q = queries[queries["query_id"].isin(qrels)].set_index("query_id")["text"].to_dict()
    qids = list(test_q)
    log.info("corpus %d docs, %d test queries", len(doc_ids), len(qids))

    results, latency = {}, {}

    t0 = time.perf_counter()
    bm25 = BM25Index(doc_ids, texts.tolist())
    log.info("BM25 index built in %.1fs", time.perf_counter() - t0)
    t0 = time.perf_counter()
    bm25_runs = {q: bm25.search(test_q[q], CANDIDATES) for q in qids}
    latency["bm25"] = (time.perf_counter() - t0) / len(qids) * 1000
    results["bm25"] = evaluate({q: [h.doc_id for h in hs] for q, hs in bm25_runs.items()}, qrels)
    log.info("bm25   %s", results["bm25"])

    t0 = time.perf_counter()
    dense = DenseIndex().build(doc_ids, texts.tolist(),
                               cache=config.ARTIFACTS_DIR / "fiqa_bge_small.npy", progress=True)
    log.info("dense index ready in %.1fs", time.perf_counter() - t0)
    t0 = time.perf_counter()
    q_emb = dense.encode_queries([test_q[q] for q in qids])
    dense_hits = dense.search_vectors(q_emb, CANDIDATES)
    latency["dense"] = (time.perf_counter() - t0) / len(qids) * 1000
    dense_runs = dict(zip(qids, dense_hits))
    results["dense"] = evaluate({q: [h.doc_id for h in hs] for q, hs in dense_runs.items()}, qrels)
    log.info("dense  %s", results["dense"])

    t0 = time.perf_counter()
    hybrid_runs = {q: rrf_fuse([bm25_runs[q], dense_runs[q]]) for q in qids}
    fuse_ms = (time.perf_counter() - t0) / len(qids) * 1000
    latency["hybrid"] = latency["bm25"] + latency["dense"] + fuse_ms
    results["hybrid"] = evaluate({q: [h.doc_id for h in hs] for q, hs in hybrid_runs.items()}, qrels)
    log.info("hybrid %s", results["hybrid"])

    reranker = Reranker()
    t0 = time.perf_counter()
    rr_runs: dict[str, list[Hit]] = {}
    for q in qids:
        rr_runs[q] = reranker.rerank(test_q[q], hybrid_runs[q][:RERANK_DEPTH], text_by_id, top=10)
    latency["hybrid_rerank"] = latency["hybrid"] + (time.perf_counter() - t0) / len(qids) * 1000
    results["hybrid_rerank"] = evaluate({q: [h.doc_id for h in hs] for q, hs in rr_runs.items()}, qrels)
    log.info("rerank %s", results["hybrid_rerank"])

    for name in results:
        results[name]["ms_per_query"] = round(latency[name], 1)
    out = {
        "dataset": {"corpus": len(doc_ids), "test_queries": len(qids)},
        "settings": {"embed_model": config.EMBED_MODEL, "rerank_model": config.RERANK_MODEL,
                     "candidates": CANDIDATES, "rerank_depth": RERANK_DEPTH, "rrf_k": 60},
        "results": results,
    }
    (config.REPORTS_DIR / "retrieval_metrics.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    run()
