import math
import pickle
import string
from collections import Counter, defaultdict
from functools import lru_cache

from nltk.stem import PorterStemmer

from .paths import CACHE_PATH, corpus_fingerprint, load_stopwords

BM25_K1 = 1.5
BM25_B = 0.75

_stemmer = PorterStemmer()
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_text(text: str) -> str:
    return text.lower().translate(_PUNCT)


@lru_cache(maxsize=1)
def stop_words() -> frozenset[str]:
    return frozenset(normalize_text(w) for w in load_stopwords())


def tokenize(text: str) -> list[str]:
    # stopwords are matched before stemming ("this" would otherwise stem to "thi" and slip through)
    return [_stemmer.stem(t) for t in normalize_text(text).split() if t not in stop_words()]


class InvertedIndex:
    path = CACHE_PATH / "keyword_index.pkl"

    def __init__(self):
        self.index = defaultdict(set)  # token -> {doc_id}
        self.tf = {}                   # doc_id -> Counter(token)
        self.doc_lengths = {}          # doc_id -> token count
        self.avg_len = 0.0
        self.fingerprint = ""          # corpus_fingerprint() of the movies it was built from

    @classmethod
    def load_or_build(cls, movies: list[dict]) -> "InvertedIndex":
        idx = cls()
        if cls.path.exists():
            with open(cls.path, "rb") as f:
                idx.__dict__.update(pickle.load(f))
        if idx.fingerprint != corpus_fingerprint(movies):  # missing or built from other data
            idx = cls()
            idx.build(movies)
        return idx

    def build(self, movies: list[dict]) -> None:
        for m in movies:
            tokens = tokenize(f"{m['title']} {m['description']}")
            for t in tokens:
                self.index[t].add(m["id"])
            self.tf[m["id"]] = Counter(tokens)
            self.doc_lengths[m["id"]] = len(tokens)
        self.avg_len = sum(self.doc_lengths.values()) / max(len(self.doc_lengths), 1)
        self.fingerprint = corpus_fingerprint(movies)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            pickle.dump(self.__dict__, f)

    def idf(self, token: str) -> float:
        n, df = len(self.doc_lengths), len(self.index.get(token, ()))
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def tf_score(self, doc_id: int, token: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        tf = self.tf[doc_id].get(token, 0)
        length_norm = 1 - b + b * self.doc_lengths[doc_id] / self.avg_len
        return tf * (k1 + 1) / (tf + k1 * length_norm)  # saturation + length normalization

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """BM25. Returns [(doc_id, score)], best first."""
        tokens = tokenize(query)
        idf = {t: self.idf(t) for t in tokens}
        candidates = set().union(*(self.index.get(t, ()) for t in tokens))
        scores = {d: sum(idf[t] * self.tf_score(d, t) for t in tokens) for d in candidates}
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
