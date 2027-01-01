import json
import re

import numpy as np

from .paths import CACHE_PATH, corpus_fingerprint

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
    index_path = CACHE_PATH / "chunk_index.npz"

    def __init__(self, movies: list[dict], fingerprint: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(MODEL_NAME, device=pick_device())
        fp = fingerprint or corpus_fingerprint(movies)
        self._chunks: list[dict] | None = None

        if self._load_fast_index(fp):
            return

        ids = {m["id"] for m in movies}
        if self.emb_path.exists() and self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if meta.get("model") == MODEL_NAME and meta.get("fingerprint") == fp:
                self.embeddings = np.load(self.emb_path)
                self._chunks = meta["chunks"]
        if not self._chunks:  # missing, or built from other data or another model
            self._build(movies, fp)

        self.movie_ids = np.array(sorted(ids))
        pos = {m: i for i, m in enumerate(self.movie_ids.tolist())}
        self.chunk_pos = np.array([pos[c["movie_id"]] for c in self._chunks], dtype=np.int32)
        self.num_chunks = len(self.chunk_pos)
        self._save_fast_index(fp)

    def _load_fast_index(self, fingerprint: str) -> bool:
        if not (self.emb_path.exists() and self.index_path.exists()):
            return False
        try:
            with np.load(self.index_path, allow_pickle=False) as idx:
                if str(idx["model"]) != MODEL_NAME or str(idx["fingerprint"]) != fingerprint:
                    return False
                self.movie_ids = idx["movie_ids"]
                self.chunk_pos = idx["chunk_pos"]
            self.embeddings = np.load(self.emb_path)
            self.num_chunks = len(self.chunk_pos)
            return True
        except (OSError, ValueError, KeyError):
            return False

    def _save_fast_index(self, fingerprint: str) -> None:
        try:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                self.index_path,
                model=np.array(MODEL_NAME),
                fingerprint=np.array(fingerprint),
                movie_ids=self.movie_ids,
                chunk_pos=self.chunk_pos,
            )
        except OSError:
            pass

    @property
    def chunks(self) -> list[dict]:
        if self._chunks is None:
            self._chunks = json.loads(self.meta_path.read_text(encoding="utf-8"))["chunks"]
        return self._chunks

    def _build(self, movies: list[dict], fingerprint: str) -> None:
        self._chunks = [
            {"movie_id": m["id"], "text": t}
            for m in movies
            for t in semantic_chunking(m.get("description", "").strip() or "No Description")
        ]
        self.embeddings = self.encode([c["text"] for c in self._chunks])
        self.emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.emb_path, self.embeddings)
        meta = {"model": MODEL_NAME, "fingerprint": fingerprint, "chunks": self._chunks}
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """Cosine similarity. Returns [(movie_id, score)], best first."""
        if not query.strip():
            return []
        scores = self.embeddings @ self.encode([QUERY_PREFIX + query])[0]  # unit vectors, so dot = cosine
        best = np.full(len(self.movie_ids), -1.0, dtype=np.float32)
        np.maximum.at(best, self.chunk_pos, scores)  # max over each movie's chunks
        n = min(limit, len(best))
        if n <= 0:
            return []
        if n < len(best):
            part = np.argpartition(-best, n - 1)[:n]
            top = part[np.argsort(-best[part])]
        else:
            top = np.argsort(-best)
        return [(int(self.movie_ids[i]), float(best[i])) for i in top]
