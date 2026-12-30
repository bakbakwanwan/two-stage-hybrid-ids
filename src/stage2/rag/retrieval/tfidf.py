from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import check, rank, unpack


class TFIDF:
    def __init__(self, **options):
        if "ngram_range" in options:
            options["ngram_range"] = tuple(options["ngram_range"])
        self.vectorizer = TfidfVectorizer(**options)

    def build(self, documents):
        self.ids, texts = unpack(documents)
        self.index = self.vectorizer.fit_transform(texts)
        self.index_bytes = sum(a.nbytes for a in (self.index.data, self.index.indices,
                                                  self.index.indptr, self.vectorizer.idf_))

    def search(self, query, top_k=10):
        check(query, top_k)
        vector = self.vectorizer.transform([query])
        if not vector.nnz:
            return []
        return rank(self.ids, cosine_similarity(vector, self.index)[0], top_k, sparse=True)
