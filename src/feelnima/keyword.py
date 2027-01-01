import heapq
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
        self._norm_k1: dict[int, float] = {}

    def _init_runtime(self) -> None:
        if self.avg_len:
            inv_avg = BM25_B / self.avg_len
            base = 1.0 - BM25_B
            self._norm_k1 = {d: BM25_K1 * (base + inv_avg * dl) for d, dl in self.doc_lengths.items()}
        else:
            self._norm_k1 = {}

    @classmethod
    def load_or_build(cls, movies: list[dict], fingerprint: str | None = None) -> "InvertedIndex":
        fp = fingerprint or corpus_fingerprint(movies)
        idx = cls()
        if cls.path.exists():
            with open(cls.path, "rb") as f:
                idx.__dict__.update(pickle.load(f))
        if idx.fingerprint != fp:  # missing or built from other data
            idx = cls()
            idx.build(movies, fingerprint=fp)
        else:
            idx._init_runtime()
        return idx

    def build(self, movies: list[dict], fingerprint: str | None = None) -> None:
        for m in movies:
            tokens = tokenize(f"{m['title']} {m['description']}")
            for t in tokens:
                self.index[t].add(m["id"])
            self.tf[m["id"]] = Counter(tokens)
            self.doc_lengths[m["id"]] = len(tokens)
        self.avg_len = sum(self.doc_lengths.values()) / max(len(self.doc_lengths), 1)
        self.fingerprint = fingerprint or corpus_fingerprint(movies)
        self._init_runtime()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        with open(self.path, "wb") as f:
            pickle.dump(state, f)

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
        if not tokens:
            return []
        if not self._norm_k1 and self.doc_lengths:
            self._init_runtime()
        scores: defaultdict[int, float] = defaultdict(float)
        k1_plus_1 = BM25_K1 + 1.0
        tf_map = self.tf
        norm_k1 = self._norm_k1
        for t, qf in Counter(tokens).items():
            docs = self.index.get(t)
            if not docs:
                continue
            weight = self.idf(t) * qf * k1_plus_1
            for d in docs:
                tf = tf_map[d][t]
                scores[d] += weight * tf / (tf + norm_k1[d])
        return heapq.nlargest(limit, scores.items(), key=lambda x: x[1])
