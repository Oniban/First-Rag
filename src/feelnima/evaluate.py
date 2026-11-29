"""Offline retrieval evaluation: P@k, Recall@k, MRR@k, nDCG@k and latency per method."""
import json
import math
import statistics
import time

from .engine import Engine
from .paths import GOLDEN_PATH, ROOT

DATASETS = {
    "tot": ROOT / "data" / "tot_benchmark.json",  # real tip-of-the-tongue questions, 1 answer each
    "golden": GOLDEN_PATH,                       # 10 hand-written queries, relevance by title
}

# (label, mode, reranker)
METHODS = [
    ("BM25", "bm25", None),
    ("Semantic", "semantic", None),
    ("RRF (k=60)", "rrf", None),
    ("Weighted (α=0.2)", "weighted", None),
    ("Weighted + cross-encoder blend", "weighted", "cross_encoder"),
]


def load_cases(name: str, engine: Engine) -> list[tuple[str, set[int]]]:
    cases = json.loads(DATASETS[name].read_text(encoding="utf-8"))["test_cases"]
    by_title = {m["title"]: m["id"] for m in engine.movies}
    out = []
    for c in cases:
        ids = set(c.get("relevant_ids") or (by_title[t] for t in c["relevant_docs"] if t in by_title))
        if ids:
            out.append((c["query"], ids))
    return out


def metrics(ranked: list[int], relevant: set[int], k: int) -> dict[str, float]:
    top = ranked[:k]
    hits = [d in relevant for d in top]
    first = next((i for i, h in enumerate(hits, 1) if h), None)
    dcg = sum(1 / math.log2(i + 1) for i, h in enumerate(hits, 1) if h)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return {
        "P@k": sum(hits) / k,
        "R@k": sum(hits) / len(relevant),
        "MRR": 1 / first if first else 0.0,
        "nDCG@k": dcg / idcg,
    }


def evaluate(engine: Engine, dataset: str = "tot", k: int = 10, methods=METHODS) -> list[dict]:
    cases = load_cases(dataset, engine)
    rows = []
    for label, mode, rerank in methods:
        per_query, latencies = [], []
        engine.search(cases[0][0], mode=mode, limit=k, rerank=rerank)  # warm-up: lazy model loads aren't latency
        for query, relevant in cases:
            t = time.perf_counter()
            _, results = engine.search(query, mode=mode, limit=k, rerank=rerank)
            latencies.append((time.perf_counter() - t) * 1000)
            per_query.append(metrics([r.doc["id"] for r in results], relevant, k))
        row = {"method": label, **{m: statistics.fmean(q[m] for q in per_query) for m in per_query[0]}}
        row["p50 ms"] = statistics.median(latencies)
        row["p95 ms"] = statistics.quantiles(latencies, n=20)[-1] if len(latencies) > 1 else latencies[0]
        rows.append(row)
    return rows


def to_markdown(rows: list[dict], k: int, dataset: str, n: int) -> str:
    cols = ["P@k", "R@k", "MRR", "nDCG@k", "p50 ms", "p95 ms"]
    head = [c.replace("@k", f"@{k}") for c in cols]
    lines = [f"Dataset: {dataset} ({n} queries)\n",
             "| Method | " + " | ".join(head) + " |",
             "|---|" + "---:|" * len(cols)]
    for r in rows:
        cells = [f"{r[c]:.0f}" if c.endswith("ms") else f"{r[c]:.3f}" for c in cols]
        lines.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _self_check():
    m = metrics([5, 1, 9], {1}, k=3)
    assert m["MRR"] == 0.5 and m["R@k"] == 1.0 and abs(m["P@k"] - 1 / 3) < 1e-9
    assert abs(m["nDCG@k"] - 1 / math.log2(3)) < 1e-9
    assert metrics([5, 6], {1}, k=2) == {"P@k": 0.0, "R@k": 0.0, "MRR": 0.0, "nDCG@k": 0.0}


if __name__ == "__main__":
    _self_check()
    print("ok")
