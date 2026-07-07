import os,json,torch
from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
from .search_utils import load_data
from dotenv import load_dotenv
from google import genai
from sentence_transformers import CrossEncoder

load_dotenv()

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable not set")

client = genai.Client(api_key=api_key)

class HybridSearch():
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_chunk_embeddings(documents)
        self.idx = InvertedIndex()

        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()
        self.idx.load()

        self._cross_encoder = None  # lazy-loaded

    @property
    def cross_encoder(self):
        if self._cross_encoder is None:
            if torch.cuda.is_available():
                machine = "cuda"
            elif torch.backends.mps.is_available():
                machine = "mps"
            else:
                machine = "cpu"
            self._cross_encoder = CrossEncoder(
                "cross-encoder/ms-marco-TinyBERT-L2-v2", device=machine
            )
        return self._cross_encoder

    def _bm25_search(self, query: str, limit: int) -> dict:
        return self.idx.bm25_search(query,limit) # {doc_id: score}
    # Mixing Scores of both the searches
    def weighted_search(self, query: str, alpha: float, limit: int = 5):
        bm25_results = self._bm25_search(query, limit=500) # {doc_id: score}
        semantic_results = self.semantic_search.search(query, limit=500) # [(score, movie_id, title)]

        semantic_lookup = {movie_id: score for score, movie_id, title in semantic_results} # {movie_id : semantic_score}

        all_doc_ids = set(bm25_results.keys()).union(set(semantic_lookup.keys()))

        bm25_scores_list = list(bm25_results.values())
        norm_bm25 = normalize(bm25_scores_list) # Turned all bm25 scores bw [0,1]
        bm25_normalized = dict(zip(bm25_results.keys(), norm_bm25))

        final_scores = {}
        for doc_id in all_doc_ids:
            bm25_score = bm25_normalized.get(doc_id, 0.0)  # 0 if missing
            semantic_score = semantic_lookup.get(doc_id, 0.0) # 0 if missing

            combined = hybrid_score(bm25_score, semantic_score, alpha)
            doc = self.idx.docmap.get(doc_id)
            if doc is not None:
                final_scores[doc_id] = (doc, bm25_score, semantic_score, combined)

        sorted_results = dict(sorted(final_scores.items(), key=lambda x: x[1][3], reverse=True)[:limit]) # {doc_id : (doc,bm25,semantic,hybrid)}
        return sorted_results
    # Mixing ranks of both the searches
    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        bm25_results = self._bm25_search(query, limit=500) # {doc_id: score}
        semantic_results = self.semantic_search.search(query, limit=500) # [(score, movie_id, title)]
        semantic_lookup = {movie_id: score for score, movie_id, title in semantic_results} # {movie_id : semantic_score}

        all_doc_ids = set(bm25_results.keys()).union(set(semantic_lookup.keys()))

        bm25_rank_lookup = {doc_id: rank for rank, doc_id in enumerate(bm25_results)}
        semantic_rank_lookup = {movie_id: rank for rank, (score, movie_id, title) in enumerate(semantic_results)}

        ranks = {}

        for doc_id in all_doc_ids:
            doc = self.idx.docmap.get(doc_id)

            bm25_rank = bm25_rank_lookup.get(doc_id,None)
            semantic_rank = semantic_rank_lookup.get(doc_id,None)

            if semantic_rank is not None and bm25_rank is not None:
                rf_score=0
                rf_score += rrf_score(bm25_rank,k)
                rf_score += rrf_score(semantic_rank,k)
                ranks[doc_id]=[doc,bm25_rank,semantic_rank,rf_score]
            elif not semantic_rank and bm25_rank!=None:
                rf_score = rrf_score(bm25_rank,k)
                ranks[doc_id]=[doc,bm25_rank,semantic_rank,rf_score]
            elif not bm25_rank and semantic_rank!=None:
                rf_score = rrf_score(semantic_rank,k)
                ranks[doc_id]=[doc,bm25_rank,semantic_rank,rf_score]

        sorted_ranks = dict(sorted(ranks.items(),key=lambda x: x[1][3],reverse=True)[:limit]) # {doc_id : (doc,bm_rank,sem_rank,rrf_score)}
        return sorted_ranks

# UTILITY FUNCTIONS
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
# SEARCH FUNCTIONS
def hybrid_search(query, alpha, limit):
    movies = load_data()
    hs = HybridSearch(movies)
    return hs.weighted_search(query, alpha, limit) # {doc_id : (doc,bm25_score,ss,hybrid)}

def rrf_search_cmd(query, k, limit, method, rerank, evaluate):
    movies = load_data()
    hs = HybridSearch(movies)
    f_results = None
    if method == "spell":
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"""Fix any spelling errors in the user-provided movie search query below.
                    Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
                    Preserve punctuation and capitalization unless a change is required for a typo fix.
                    If there are no spelling errors, or if you're unsure, output the original query unchanged.
                    Output only the final query text, nothing else.
                    User query: "{query}""")
        query = res.text
    if method == "rewrite":
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"""Rewrite the user-provided movie search query below to be more specific and searchable.
                        Consider:
                        - Common movie knowledge (famous actors, popular films)
                        - Genre conventions (horror = scary, animation = cartoon)
                        - Keep the rewritten query concise (under 10 words)
                        - It should be a Google-style search query, specific enough to yield relevant results
                        - Don't use boolean logic

                        Examples:
                        - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
                        - "movie about bear in london with marmalade" -> "Paddington London marmalade"
                        - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

                        If you cannot improve the query, output the original unchanged.
                        Output only the rewritten query text, nothing else.
                        User query: "{query}"
            """)
        query = res.text
    if method == "expand":
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"""Expand the user-provided movie search query below with related terms.
                        Add synonyms and related concepts that might appear in movie descriptions.
                        Keep expansions relevant and focused.
                        Output only the additional terms; they will be appended to the original query.

                        Examples:
                        - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
                        - "action movie with bear" -> "action thriller bear chase fight adventure"
                        - "comedy with bear" -> "comedy funny bear humor lighthearted"
                        User query: {query}""")
        query = res.text
    if rerank == "individual":
        results = hs.rrf_search(query, k, limit*5)
        for doc_id in results:
            res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"""Rate how well this movie matches the search query.
                    Query: "{query}"
                    Movie: {results[doc_id][0].get("title", "")} - {results[doc_id][0].get("document", "")}

                    Consider:
                    - Direct relevance to query
                    - User intent (what they're looking for)
                    - Content appropriateness

                    Rate 0-10 (10 = perfect match).
                    Output ONLY the number(float) in your response, no other text or explanation.

                    Score:""")
            results[doc_id][3]=float(res.text)
        f_results = dict(sorted(results.items(),key=lambda x: x[1][3],reverse=True)[:limit])

    if rerank == "batch":
        results = hs.rrf_search(query, k, limit*5)
        doc_lines = []
        for doc_id in results:
            title = results[doc_id][0]['title']
            description = results[doc_id][0]['description']
            doc_lines.append(f"ID: {doc_id}\nTitle: {title}\nDescription: {description}")
        docs = "\n\n".join(doc_lines)
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"""Rank the movies listed below by relevance to the following search query.
                        Query: "{query}" Movies: {docs}
                        Return the movie IDs in order of relevance, best match first.
                        Your response must be a raw JSON array of integers.
                        Do not wrap the JSON in Markdown. Do not use a ```json code block.
                        Do not include any explanatory text.

                        For example:
                        [75, 12, 34, 2, 1]
                        Ranking:""")
        results = json.loads(res.text.strip().removeprefix("```json").removesuffix("```").strip())
        docmap = hs.idx.docmap
        batch_results= {}
        for ranking,doc_id in enumerate(results):
            doc = docmap.get(doc_id)
            batch_results[doc_id] = [doc,doc.get('title'),ranking+1]
        f_results = batch_results

    if rerank == "cross_encoder":
        results = hs.rrf_search(query, k, limit*5)
        pairs = []

        for doc_id in results:
            pairs.append([query, f"{results[doc_id][0]['title']}+{results[doc_id][0]['description']}"])

        scores = hs.cross_encoder.predict(pairs)
        ce_results = {}

        for score, doc_id in zip(scores, results):
            stuff = results[doc_id]
            ce_results[doc_id] = [stuff[0], stuff[1], stuff[2], score]
        sorted_ce_results = dict(sorted(ce_results.items(), key=lambda x: x[1][3], reverse=True)[:limit])
        f_results = sorted_ce_results

    if not f_results:
        f_results = hs.rrf_search(query, k, limit)

    if evaluate:
        result_titles = []
        for doc_id in f_results:
            first = f_results[doc_id][0]
            # "batch" stores a title string at index 0; other methods store the full doc dict
            title = first.get("title") if isinstance(first, dict) else first
            result_titles.append(title)

        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"""Rate how relevant each result is to this query on a 0-3 scale:
                Query: "{query}"

                Results:
                {chr(10).join(result_titles)}

                Scale:
                - 3: Highly relevant
                - 2: Relevant
                - 1: Marginally relevant
                - 0: Not relevant

                Do NOT give any numbers other than 0, 1, 2, or 3.

                Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

                [2, 0, 3, 2, 0, 1]""")
        results = json.loads(res.text.strip().removeprefix("```json").removesuffix("```").strip())
        print("The LLM Evaluated these Results with the following scores: ")
        for index, title in enumerate(result_titles):
            print(f"{title} :{results[index]}")
        print()

    return f_results
