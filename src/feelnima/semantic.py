import json
import re

import numpy as np

from .paths import CACHE_PATH

# bge-small beat all-MiniLM-L6-v2 on the tip-of-the-tongue benchmark (README: Retrieval Evaluation)
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's retrieval instruction


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def semantic_chunking(text: str, max_chunk_size: int = 4, overlap: int = 1) -> list[str]:
    """Overlapping windows of `max_chunk_size` sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    step = max_chunk_size - overlap
    if step <= 0:
        raise ValueError("Overlap must be less than chunk size")
    chunks = []
    for i in range(0, len(sentences), step):
        chunks.append(" ".join(sentences[i:i + max_chunk_size]))
        if i + max_chunk_size >= len(sentences):
            break
    return chunks


class SemanticIndex:
    """Chunked dense search: a movie scores as its best-matching chunk."""

    emb_path = CACHE_PATH / "chunk_embeddings.npy"
    meta_path = CACHE_PATH / "chunks.json"

    def __init__(self, movies: list[dict]):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(MODEL_NAME, device=pick_device())
        ids = {m["id"] for m in movies}
        self.chunks: list[dict] = []
        if self.emb_path.exists() and self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if meta.get("model") == MODEL_NAME:
                self.embeddings = np.load(self.emb_path)
                self.chunks = meta["chunks"]
        if {c.get("movie_id") for c in self.chunks} != ids:  # missing, stale, or built with another model
            self._build(movies)

        self.movie_ids = np.array(sorted(ids))
        pos = {m: i for i, m in enumerate(self.movie_ids.tolist())}
        self.chunk_pos = np.array([pos[c["movie_id"]] for c in self.chunks])

    def _build(self, movies: list[dict]) -> None:
        self.chunks = [
            {"movie_id": m["id"], "text": t}
            for m in movies
            for t in semantic_chunking(m.get("description", "").strip() or "No Description")
        ]
        self.embeddings = self.encode([c["text"] for c in self.chunks])
        CACHE_PATH.mkdir(exist_ok=True)
        np.save(self.emb_path, self.embeddings)
        self.meta_path.write_text(json.dumps({"model": MODEL_NAME, "chunks": self.chunks}), encoding="utf-8")

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """Cosine similarity. Returns [(movie_id, score)], best first."""
        if not query.strip():
            return []
        scores = self.embeddings @ self.encode([QUERY_PREFIX + query])[0]  # unit vectors, so dot = cosine
        best = np.full(len(self.movie_ids), -1.0)
        np.maximum.at(best, self.chunk_pos, scores)  # max over each movie's chunks
        top = np.argsort(-best)[:limit]
        return [(int(self.movie_ids[i]), float(best[i])) for i in top]
