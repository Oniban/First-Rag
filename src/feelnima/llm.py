import json
import os
from collections.abc import Iterator
from functools import lru_cache

MODEL = "gemini-3.5-flash-lite"


@lru_cache(maxsize=1)
def client():
    # created on first use so BM25/semantic search work without a key
    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set (needed for enhance, LLM rerank, answers and judging)")
    return genai.Client(api_key=key)


@lru_cache(maxsize=512)
def generate(prompt: str) -> str:
    return client().models.generate_content(model=MODEL, contents=prompt).text.strip()


def stream(prompt: str) -> Iterator[str]:
    for chunk in client().models.generate_content_stream(model=MODEL, contents=prompt):
        if chunk.text:
            yield chunk.text


def parse_json(text: str):
    return json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())


ENHANCE = {
    "spell": """Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}\"""",
    "rewrite": """Rewrite the user-provided movie search query below to be more specific and searchable.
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
User query: "{query}\"""",
    "expand": """Expand the user-provided movie search query below with related terms.
Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"
User query: {query}""",
}

RERANK_ONE = """Rate how well this movie matches the search query.
Query: "{query}"
Movie: {title} - {description}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number (float) in your response, no other text or explanation.

Score:"""

RERANK_BATCH = """Rank the movies listed below by relevance to the following search query.
Query: "{query}"

Movies:
{docs}

Return the movie IDs in order of relevance, best match first.
Your response must be a raw JSON array of integers.
Do not wrap the JSON in Markdown. Do not include any explanatory text.

For example:
[75, 12, 34, 2, 1]
Ranking:"""

JUDGE = """Rate how relevant each result is to this query on a 0-3 scale:
Query: "{query}"

Results:
{titles}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.
Return ONLY the scores in the same order you were given the results, as a valid JSON list, nothing else. For example:
[2, 0, 3, 2, 0, 1]"""

_DIRECT = (
    "Do not include any greeting, preamble, intro, or outro (no welcome message, brand name, or closing remarks). "
    "Output only the useful answer based on the provided documents. "
    "Use clean, concise Markdown (bold movie titles, short bullet points when listing movies) without headings."
)

ANSWER = {
    "rag": f"""Answer the user's movie query using only the provided documents.
{_DIRECT}
Recommend the best matching movies and briefly explain why each fits the query.

Query: {{query}}

Documents:
{{docs}}

Answer:""",
    "summarize": f"""Synthesize the most useful information from the provided movie results to answer the query.
{_DIRECT}
Keep it dense and concise (3-4 sentences or short bullets) covering key plot, genre, and relevance.

Query: {{query}}

Search results:
{{docs}}

Answer:""",
    "citation": f"""Answer the query using only the provided movie documents, citing sources inline.
{_DIRECT}
- Cite sources in the format [1], [2], etc. when referencing a movie
- If sources disagree, note the difference briefly
- If the answer isn't in the provided documents, say "Not enough information in the retrieved results."

Query: {{query}}

Documents:
{{docs}}

Answer:""",
    "question": f"""Answer the user's question directly using only the provided movie documents.
{_DIRECT}
Be direct, concise, and natural—skip filler and hype.

Question: {{query}}

Documents:
{{docs}}

Answer:""",
}
