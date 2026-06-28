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

        all_doc_ids = set(bm25_results.keys()).union(set(semantic_lookup.keys()))

        bm25_scores_list = list(bm25_results.values())
        norm_bm25 = normalize(bm25_scores_list)
        bm25_normalized = dict(zip(bm25_results.keys(), norm_bm25))

        semantic_scores_list = list(semantic_lookup.values())
        norm_semantic = normalize(semantic_scores_list)
        semantic_normalized = dict(zip(semantic_lookup.keys(), norm_semantic))

        final_scores = {}
        for doc_id in all_doc_ids:
            bm25_score = bm25_normalized.get(doc_id, 0.0)  # 0 if missing
            semantic_score = semantic_normalized.get(doc_id, 0.0) # 0 if missing
            combined = hybrid_score(bm25_score, semantic_score, alpha)
            doc = self.idx.docmap.get(doc_id)
            if doc is not None:
                final_scores[doc_id] = (doc, bm25_score, semantic_score, combined)

        sorted_results = dict(sorted(final_scores.items(), key=lambda x: x[1][3], reverse=True)[:limit])
        return sorted_results

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        bm25_results = self._bm25_search(query, limit=500) # {doc_id: score}
        semantic_results = self.semantic_search.search(query, limit=500) # [(score, movie_id, title)]
        semantic_lookup = {movie_id: score for score, movie_id, title in semantic_results} # {movie_id : semantic_score}
        all_doc_ids = set(bm25_results.keys()).union(set(semantic_lookup.keys()))

        ranks = {}

        for doc_id in all_doc_ids:
            doc = self.idx.docmap.get(doc_id)
            bm25_rank,semantic_rank=None,None
            if doc_id in bm25_results:
                bm25_rank = list(bm25_results).index(doc_id)
            if doc_id in semantic_results:
                semantic_rank = list(semantic_lookup).index(doc_id)
            if semantic_rank is not None and bm25_rank is not None:
                rf_score=0
                rf_score += rrf_score(bm25_rank,k)
                rf_score += rrf_score(semantic_rank,k)
                ranks[doc_id]=(doc,bm25_rank,semantic_rank,rf_score)
            elif not semantic_rank and bm25_rank!=None:
                rf_score = rrf_score(bm25_rank,k)
                ranks[doc_id]=(doc,bm25_rank,semantic_rank,rf_score)
            elif not bm25_rank and semantic_rank!=None:
                rf_score = rrf_score(semantic_rank,k)
                ranks[doc_id]=(doc,bm25_rank,semantic_rank,rf_score)

        sorted_ranks = dict(sorted(ranks.items(),key=lambda x: x[1][3],reverse=True)[:limit]) # {doc_id : (doc,bm_rank,sem_rank,rrf_score)}
        return sorted_ranks

def hybrid_search(query, alpha, limit):
    movies = load_data()
    hs = HybridSearch(movies)
    return hs.weighted_search(query, alpha, limit) # {doc_id : (doc,bm25_score,ss,hybrid)}

def rrf_search(query, k, limit):
    movies = load_data()
    hs = HybridSearch(movies)
    return hs.rrf_search(query, k, limit) # {doc_id : (doc,bm_rank,sem_rank,rrf_score)}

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

def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)
