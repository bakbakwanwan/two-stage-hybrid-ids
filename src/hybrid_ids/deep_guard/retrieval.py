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



from sklearn.feature_extraction.text import CountVectorizer




class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.vectorizer = CountVectorizer(binary=False, dtype=np.float64)

    def build(self, documents):
        self.ids, texts = unpack(documents)
        matrix = self.vectorizer.fit_transform(texts).tocsr()
        lengths = np.asarray(matrix.sum(axis=1)).ravel()
        df = np.bincount(matrix.indices, minlength=matrix.shape[1])
        idf = np.log1p((len(texts) - df + 0.5) / (df + 0.5))
        scale = self.k1 * (1 - self.b + self.b * lengths / lengths.mean())
        tf = matrix.data
        matrix.data = idf[matrix.indices] * (self.k1 + 1) * tf / (
            tf + np.repeat(scale, np.diff(matrix.indptr)))
        self.index = matrix.tocsc()
        self.index_bytes = sum(a.nbytes for a in (self.index.data, self.index.indices, self.index.indptr))

    def search(self, query, top_k=10):
        check(query, top_k)
        terms = self.vectorizer.transform([query]).indices
        if not terms.size:
            return []
        scores = np.asarray(self.index[:, terms].sum(axis=1)).ravel()
        return rank(self.ids, scores, top_k, sparse=True)
