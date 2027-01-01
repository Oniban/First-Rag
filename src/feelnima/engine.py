from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import llm
from .keyword import InvertedIndex
from .paths import load_movies_with_fingerprint
from .semantic import SemanticIndex, pick_device

MODES = ("weighted", "rrf", "bm25", "semantic")
ENHANCERS = tuple(llm.ENHANCE)
RERANKERS = ("cross_encoder", "individual", "batch")
STYLES = tuple(llm.ANSWER)

CANDIDATES = 500       # per retriever, before fusion
RERANK_POOL = 3        # rerankers see limit * RERANK_POOL candidates
RERANK_MAX_CHARS = 800 # cap description length so long synopses don't bloat cross-encoder batch padding
ANSWER_MAX_CHARS = 600 # cap per-movie description sent to the LLM to reduce input tokens and TTFT
# Tuned on the MS-ToT half of data/tot_benchmark.json, checked on the held-out TREC half
DEFAULT_ALPHA = 0.2    # BM25 weight in weighted fusion (semantic gets 1 - alpha)
CE_BLEND = 0.3         # cross-encoder share of the final score; replacing the first-stage score outright hurt


@dataclass(slots=True)
class Result:
    doc: dict
    score: float
    bm25_rank: int | None = None  # 1-based; None = not retrieved by BM25
    sem_rank: int | None = None   # 1-based; None = not retrieved semantically

    @property
    def title(self) -> str:
        return self.doc["title"]


def normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if lo == hi:
        return [1.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


def _trim(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def format_docs(results: list[Result], max_chars: int = ANSWER_MAX_CHARS) -> str:
    # numbered so citations like [1], [2] map back to a result
    return "\n\n".join(
        f"[{i}] {r.title}: {_trim(r.doc['description'], max_chars)}" for i, r in enumerate(results, 1)
    )


def _to_float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return 0.0  # unparseable LLM reply ranks last


class Engine:
    """Loads data, indexes and models once. The only object a UI needs."""

    def __init__(self, progress: Callable[[str], None] = lambda step: None):
        progress("Loading movies")
        self.movies, fingerprint = load_movies_with_fingerprint()
        self.docmap = {m["id"]: m for m in self.movies}
        progress("Loading keyword index")
        self.keyword = InvertedIndex.load_or_build(self.movies, fingerprint=fingerprint)
        progress("Loading embedding model and chunk vectors")
        self.semantic = SemanticIndex(self.movies, fingerprint=fingerprint)
        self._cross_encoder = None
        self._pool: ThreadPoolExecutor | None = None

    def _get_pool(self) -> ThreadPoolExecutor:
        pool = getattr(self, "_pool", None)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=2)
            self._pool = pool
        return pool

    def _retrieve_both(self, query: str) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        pool = self._get_pool()
        kw_fut = pool.submit(self.keyword.search, query, CANDIDATES)
        sem_fut = pool.submit(self.semantic.search, query, CANDIDATES)
        return kw_fut.result(), sem_fut.result()

    def _fuse(self, bm25: list[tuple[int, float]], sem: list[tuple[int, float]],
              mode: str, limit: int, k: int, alpha: float) -> list[Result]:
        bm25_rank = {d: i for i, (d, _) in enumerate(bm25, 1)}
        sem_rank = {d: i for i, (d, _) in enumerate(sem, 1)}

        if mode == "weighted":
            bm25_norm = dict(zip(bm25_rank, normalize([s for _, s in bm25])))
            sem_score = dict(sem)
            def score(d): return alpha * bm25_norm.get(d, 0.0) + (1 - alpha) * sem_score.get(d, 0.0)
        elif mode == "rrf":
            def score(d): return sum(1 / (k + ranks[d]) for ranks in (bm25_rank, sem_rank) if d in ranks)
        else:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")

        results = [Result(self.docmap[d], score(d), bm25_rank.get(d), sem_rank.get(d))
                   for d in bm25_rank.keys() | sem_rank.keys()]
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]

    @property
    def cross_encoder(self):
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            device = pick_device()
            ce = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2", device=device)
            if device == "cpu":
                import torch

                torch.ao.quantization.quantize_dynamic(ce.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
            self._cross_encoder = ce
        return self._cross_encoder

    # --- pipeline stages (callable one by one, e.g. to show progress) ---

    def enhance(self, query: str, method: str | None) -> str:
        if not method:
            return query
        out = llm.generate(llm.ENHANCE[method].format(query=query))
        return f"{query} {out}" if method == "expand" else out

    def retrieve(self, query: str, mode: str = "weighted", limit: int = 5, k: int = 60,
                 alpha: float = DEFAULT_ALPHA) -> list[Result]:
        if mode == "bm25":
            return [Result(self.docmap[d], s, bm25_rank=i)
                    for i, (d, s) in enumerate(self.keyword.search(query, limit), 1)]
        if mode == "semantic":
            return [Result(self.docmap[d], s, sem_rank=i)
                    for i, (d, s) in enumerate(self.semantic.search(query, limit), 1)]
        if mode not in ("weighted", "rrf"):
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")

        bm25, sem = self._retrieve_both(query)
        return self._fuse(bm25, sem, mode, limit, k, alpha)

    def retrieve_compare(self, query: str, limit: int = 5, k: int = 60,
                         alpha: float = DEFAULT_ALPHA) -> dict[str, list[Result]]:
        """Run BM25 and semantic once, returning bm25, semantic, and weighted rankings."""
        bm25, sem = self._retrieve_both(query)
        return {
            "bm25": [Result(self.docmap[d], s, bm25_rank=i) for i, (d, s) in enumerate(bm25[:limit], 1)],
            "semantic": [Result(self.docmap[d], s, sem_rank=i) for i, (d, s) in enumerate(sem[:limit], 1)],
            "weighted": self._fuse(bm25, sem, "weighted", limit, k, alpha),
        }

    def rerank(self, query: str, results: list[Result], method: str, limit: int) -> list[Result]:
        if method == "cross_encoder":
            pairs = [(query, f"{r.title}: {_trim(r.doc['description'], RERANK_MAX_CHARS)}") for r in results]
            ce = normalize([float(s) for s in self.cross_encoder.predict(pairs)])
            first = normalize([r.score for r in results])
            for r, c, f in zip(results, ce, first):
                r.score = CE_BLEND * c + (1 - CE_BLEND) * f
        elif method == "individual":
            prompts = [llm.RERANK_ONE.format(query=query, title=r.title, description=r.doc["description"])
                       for r in results]
            with ThreadPoolExecutor(8) as pool:
                for r, reply in zip(results, pool.map(llm.generate, prompts)):
                    r.score = _to_float(reply)
        elif method == "batch":
            docs = "\n\n".join(f"ID: {r.doc['id']}\nTitle: {r.title}\nDescription: {r.doc['description']}"
                               for r in results)
            order = llm.parse_json(llm.generate(llm.RERANK_BATCH.format(query=query, docs=docs)))
            by_id = {r.doc["id"]: r for r in results}
            ranked = {int(i): by_id[int(i)] for i in order if str(i).isdigit() and int(i) in by_id}  # drop made-up IDs
            results = list(ranked.values())
            for n, r in enumerate(results):
                r.score = float(len(results) - n)
        else:
            raise ValueError(f"unknown reranker {method!r}, expected one of {RERANKERS}")
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]

    # --- convenience: the whole pipeline ---

    def search(self, query: str, mode: str = "weighted", limit: int = 5, k: int = 60, alpha: float = DEFAULT_ALPHA,
               enhance: str | None = None, rerank: str | None = None) -> tuple[str, list[Result]]:
        """Returns (query actually searched, results)."""
        query = self.enhance(query, enhance)
        if not rerank:
            return query, self.retrieve(query, mode, limit, k, alpha)
        pool = self.retrieve(query, mode, limit * RERANK_POOL, k, alpha)
        return query, self.rerank(query, pool, rerank, limit)

    def answer(self, query: str, results: list[Result], style: str = "rag") -> Iterator[str]:
        """Streams the generated answer as text chunks."""
        return llm.stream(llm.ANSWER[style].format(query=query, docs=format_docs(results)))

    def judge(self, query: str, results: list[Result]) -> list[int]:
        """LLM relevance grade (0-3) per result."""
        titles = "\n".join(r.title for r in results)
        return llm.parse_json(llm.generate(llm.JUDGE.format(query=query, titles=titles)))
