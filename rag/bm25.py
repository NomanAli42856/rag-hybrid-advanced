"""Sparse (keyword) retrieval with BM25."""
import re

from rank_bm25 import BM25Okapi

try:  # light stemming makes 'producers' match 'producer'; optional dependency
    from nltk.stem import PorterStemmer

    _stem = PorterStemmer().stem
except Exception:  # pragma: no cover
    def _stem(w):
        return w

STOP = set("""a an and are as at be by can do does for from how i in is it its of on or that the this to was what when where which who why will with you your
should would could about into than then them they their there these those been being have has had not no use used using""".split())


def tokenize(text: str):
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


class BM25Index:
    def __init__(self, chunks):
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def scores(self, query: str):
        return self.bm25.get_scores(tokenize(query))

    def search(self, query: str, k: int = 20):
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [(i, float(sc[i])) for i in order]
