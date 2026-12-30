from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    rank: int
    score: float


def unpack(documents):
    if not documents:
        raise ValueError("Empty corpus")
    return [d["doc_id"] for d in documents], [d["text"] for d in documents]


def check(query, top_k):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Invalid Query")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("Invalid top_k")


def rank(ids, scores, top_k, sparse=False):
    if not np.isfinite(scores).all():
        raise ArithmeticError("Non-finite scores")
    best = {}
    for key, score in zip(ids, scores.tolist(), strict=True):
        if not sparse or score > 0:
            best[key] = max(score, best.get(key, -np.inf))
    ordered = sorted(best, key=lambda k: (-best[k], k))
    return [SearchHit(key, i, best[key]) for i, key in enumerate(ordered[:top_k], 1)]


def create(key, cfg):
    if key == "R0":
        from .tfidf import TFIDF
        return TFIDF(**cfg["tfidf"])
    if key == "R1":
        from .bm25 import BM25
        return BM25(**cfg["bm25"])
    from .dense import Dense
    return Dense(cfg["dense"][key], cfg["protocol"]["document_batch"])
