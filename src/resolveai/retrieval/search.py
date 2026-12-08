"""Reusable retrieval components: BM25, dense (FAISS), hybrid fusion, reranking.

Used both by the FiQA benchmark and by the agent's knowledge-base search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from resolveai import config

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be but by for from has have i if in into is it its my of on or "
    "so that the their there this to was what when where which who why will with you "
    "your do does did can could should would me we our".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    doc_id: str
    score: float


class BM25Index:
    """Okapi BM25 over pre-tokenised documents (rank_bm25)."""

    def __init__(self, doc_ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.doc_ids = list(doc_ids)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts], k1=k1, b=b)

    def search(self, query: str, k: int = 100) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.doc_ids[i], float(scores[i])) for i in top]


class DenseIndex:
    """Sentence-transformer embeddings with exact inner-product search.

    Uses a NumPy matrix product rather than FAISS: FAISS's IndexFlatIP is the same
    exact brute-force search, but the FAISS and PyTorch macOS wheels each bundle
    libomp and crash when loaded in one process. At this scale (57K x 384) exact
    search takes a few milliseconds per query.
    """

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge models

    def __init__(self, model_name: str = config.EMBED_MODEL, max_seq_length: int = 256):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = max_seq_length
        self.doc_ids: list[str] = []
        self.index = None

    def _encode(self, texts, batch_size=64, progress=False) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=progress, convert_to_numpy=True).astype("float32")

    def build(self, doc_ids: list[str], texts: list[str], cache: Path | None = None,
              progress: bool = False) -> DenseIndex:
        if cache is not None and cache.exists():
            emb = np.load(cache)
        else:
            emb = self._encode(texts, progress=progress)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, emb)
        self.doc_ids = list(doc_ids)
        self.index = emb  # (n_docs, dim), L2-normalised
        return self

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        prefix = self.QUERY_PREFIX if "bge" in self.model_name else ""
        return self._encode([prefix + q for q in queries])

    def search_vectors(self, q_emb: np.ndarray, k: int = 100) -> list[list[Hit]]:
        k = min(k, len(self.doc_ids))
        out = []
        for start in range(0, len(q_emb), 256):  # chunk queries to bound memory
            sims = q_emb[start:start + 256] @ self.index.T
            top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            for row, idx in zip(sims, top):
                idx = idx[np.argsort(-row[idx])]
                out.append([Hit(self.doc_ids[i], float(row[i])) for i in idx])
        return out

    def search(self, query: str, k: int = 100) -> list[Hit]:
        return self.search_vectors(self.encode_queries([query]), k)[0]


def rrf_fuse(rankings: list[list[Hit]], k: int = 60, top: int = 100,
             weights: list[float] | None = None) -> list[Hit]:
    """(Weighted) Reciprocal Rank Fusion: score = sum_i w_i / (k + rank_i)."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = {}
    for w, hits in zip(weights, rankings):
        for rank, h in enumerate(hits, start=1):
            fused[h.doc_id] = fused.get(h.doc_id, 0.0) + w / (k + rank)
    best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top]
    return [Hit(d, s) for d, s in best]


class Reranker:
    """Cross-encoder that scores (query, passage) pairs jointly."""

    def __init__(self, model_name: str = config.RERANK_MODEL):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=384)

    def rerank(self, query: str, hits: list[Hit], texts: dict[str, str], top: int = 10) -> list[Hit]:
        if not hits:
            return []
        pairs = [(query, texts[h.doc_id]) for h in hits]
        scores = self.model.predict(pairs, batch_size=64, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))[:top]
        return [Hit(hits[i].doc_id, float(scores[i])) for i in order]
