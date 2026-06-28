import os
from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
from .search_utils import load_data

class HybridSearch():
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()
        self.idx.load()  # Load once here

    def _bm25_search(self, query: str, limit: int) -> dict:
        return self.idx.bm25_search(query,limit) # Assuming this returns a dict

    def weighted_search(self, query: str, alpha: float, limit: int = 5):
        bm25_results = self._bm25_search(query, limit=500) # {doc_id: score}
        semantic_results = self.semantic_search.search(query, limit=500) # [(score, movie_id, title)]

        semantic_lookup = {movie_id: score for score, movie_id, title in semantic_results} # {movie_id : semantic_score}

        # Get the union of all document IDs from both retrievers
        all_doc_ids = set(bm25_results.keys()).union(set(semantic_lookup.keys()))

        # Normalize BM25 scores
        bm25_scores_list = list(bm25_results.values())
        norm_bm25 = normalize(bm25_scores_list)
        bm25_normalized = dict(zip(bm25_results.keys(), norm_bm25))

        final_scores = {}
        for doc_id in all_doc_ids:
            bm25_score = bm25_normalized.get(doc_id, 0.0)  # 0 if missing
            semantic_score = semantic_lookup.get(doc_id, 0.0) # 0 if missing
            combined = hybrid_score(bm25_score, semantic_score, alpha)
            final_scores[doc_id] = (self.idx.docmap[doc_id], bm25_score, semantic_score, combined)

        # FIX 3: Sort and return a Dictionary with a slice
        sorted_results = dict(sorted(final_scores.items(), key=lambda x: x[1][3], reverse=True)[:limit])
        return sorted_results

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        raise NotImplementedError("RRF hybrid search is not implemented yet.")

# FIX 4: Corrected top-level function
def hybrid_search(query, alpha, limit):
    movies = load_data()
    hs = HybridSearch(movies)
    return hs.weighted_search(query, alpha, limit) # {doc_id : (doc,bm25_score,ss,hybrid)}

def normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if min_score == max_score:
        return [1.0 for _ in scores]

    return [(s - min_score) / (max_score - min_score) for s in scores]

def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score
