"""Knowledge base: load the help articles and search them (hybrid + rerank).

Articles live in knowledge_base/*.md as `## <id>: <title>` sections. They are
short (one topic each), so each article is one retrievable chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from resolveai import config
from resolveai.retrieval.search import BM25Index, DenseIndex, Hit, Reranker, rrf_fuse

_HEADER = re.compile(r"^##\s+([a-z0-9-]+):\s*(.+)$", re.M)


@dataclass
class Article:
    id: str
    title: str
    text: str
    source: str

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.text}"


@dataclass
class KBResult:
    article: Article
    score: float          # cross-encoder relevance (logit)


def load_articles(kb_dir: Path = config.KB_DIR) -> list[Article]:
    articles = []
    for path in sorted(kb_dir.glob("*.md")):
        body = path.read_text()
        matches = list(_HEADER.finditer(body))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            text = " ".join(body[m.end():end].split())
            articles.append(Article(m.group(1), m.group(2).strip(), text, path.name))
    ids = [a.id for a in articles]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate article ids: {sorted(dupes)}")
    return articles


class KnowledgeBase:
    def __init__(self, articles: list[Article] | None = None, use_reranker: bool = True):
        self.articles = articles or load_articles()
        self.by_id = {a.id: a for a in self.articles}
        ids = [a.id for a in self.articles]
        texts = [a.full_text for a in self.articles]
        self.bm25 = BM25Index(ids, texts)
        self.dense = DenseIndex().build(ids, texts)
        self.reranker = Reranker() if use_reranker else None
        self.text_by_id = dict(zip(ids, texts))

    def search(self, query: str, k: int = 3, candidates: int = 10) -> list[KBResult]:
        fused = rrf_fuse([self.bm25.search(query, candidates), self.dense.search(query, candidates)],
                         top=candidates)
        if self.reranker is not None:
            hits = self.reranker.rerank(query, fused, self.text_by_id, top=k)
        else:
            hits = fused[:k]
        return [KBResult(self.by_id[h.doc_id], h.score) for h in hits]


@lru_cache(maxsize=1)
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()


__all__ = ["Article", "KBResult", "KnowledgeBase", "Hit", "get_kb", "load_articles"]
