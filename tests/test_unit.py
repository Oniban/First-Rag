"""Fast tests: no models, no network, no built indexes. These run in CI on every OS."""
import math
import re
import subprocess
import sys

import pytest

from feelnima import llm
from feelnima.engine import CE_BLEND, Engine, Result, format_docs, normalize
from feelnima.evaluate import load_cases, metrics
from feelnima.keyword import InvertedIndex, tokenize
from feelnima.paths import corpus_fingerprint, load_movies
from feelnima.semantic import semantic_chunking
from feelnima.tui import render_answer, score_bar, short

MOVIES = [
    {"id": 1, "title": "Grizzly Night", "description": "A grizzly bear stalks campers in a dark forest."},
    {"id": 2, "title": "Paris Heist", "description": "A gentleman thief plans a jewel heist in Paris."},
    {"id": 3, "title": "Ocean Deep", "description": "Divers find a sunken ship and a giant squid."},
    {"id": 4, "title": "Bear Hug", "description": "A comedy about a lonely bear who opens a bakery."},
]


class FakeSemantic:
    def __init__(self, ranking):
        self.ranking = ranking  # [(movie_id, score)], best first

    def search(self, query, limit):
        return self.ranking[:limit]


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores

    def predict(self, pairs):
        return self.scores[: len(pairs)]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(InvertedIndex, "path", tmp_path / "keyword_index.pkl")
    e = Engine.__new__(Engine)  # skip __init__: no real data or models
    e.movies = MOVIES
    e.docmap = {m["id"]: m for m in MOVIES}
    e.keyword = InvertedIndex.load_or_build(MOVIES)
    e.semantic = FakeSemantic([(3, 0.9), (1, 0.8), (4, 0.5), (2, 0.1)])
    e._cross_encoder = None
    return e


def ids(results):
    return [r.doc["id"] for r in results]


# --- text processing ---

def test_tokenize_drops_stopwords_before_stemming():
    assert tokenize("This is the movie") == ["movi"]


def test_semantic_chunking_overlaps():
    assert semantic_chunking("A. B. C. D. E.", max_chunk_size=2, overlap=1) == ["A. B.", "B. C.", "C. D.", "D. E."]
    with pytest.raises(ValueError):
        semantic_chunking("A. B.", max_chunk_size=2, overlap=2)


# --- BM25 + cache ---

def test_bm25_ranks_matching_movies(engine):
    results = engine.keyword.search("grizzly bear forest", 10)
    assert results[0][0] == 1
    assert {d for d, _ in results} == {1, 4}  # only movies containing a query term
    assert all(score > 0 for _, score in results)


def test_keyword_cache_rebuilds_when_data_changes(engine):
    assert InvertedIndex.load_or_build(MOVIES).fingerprint == engine.keyword.fingerprint
    edited = [dict(m) for m in MOVIES]
    edited[2]["description"] = "A grizzly bear swims in the ocean."
    rebuilt = InvertedIndex.load_or_build(edited)
    assert rebuilt.fingerprint == corpus_fingerprint(edited) != engine.keyword.fingerprint
    assert 3 in {d for d, _ in rebuilt.search("grizzly", 10)}


# --- fusion ---

def test_rrf_scores_sum_reciprocal_ranks(engine):
    results = engine.retrieve("grizzly bear forest", "rrf", limit=4, k=60)
    by_id = {r.doc["id"]: r for r in results}
    one = by_id[1]  # BM25 #1, semantic #2
    assert (one.bm25_rank, one.sem_rank) == (1, 2)
    assert math.isclose(one.score, 1 / 61 + 1 / 62)
    assert ids(results)[0] == 1


def test_weighted_alpha_extremes_follow_one_retriever(engine):
    # min-max gives the weakest BM25 hit 0, tying it with semantic-only docs, so only the top is fixed
    assert ids(engine.retrieve("grizzly bear forest", "weighted", limit=1, alpha=1.0)) == [1]
    assert ids(engine.retrieve("grizzly bear forest", "weighted", limit=2, alpha=0.0)) == [3, 1]


def test_single_retriever_modes(engine):
    assert ids(engine.retrieve("anything", "semantic", limit=2)) == [3, 1]
    assert engine.retrieve("grizzly", "bm25", limit=5)[0].bm25_rank == 1
    with pytest.raises(ValueError):
        engine.retrieve("x", "nope")


def test_normalize():
    assert normalize([2.0, 4.0, 3.0]) == [0.0, 1.0, 0.5]
    assert normalize([5.0, 5.0]) == [1.0, 1.0]
    assert normalize([]) == []


# --- reranking (fake models / LLM) ---

def test_cross_encoder_is_blended_not_replacing(engine):
    first = engine.retrieve("grizzly bear forest", "weighted", limit=3)
    first_norm = dict(zip(ids(first), normalize([r.score for r in first])))
    engine._cross_encoder = FakeCrossEncoder([0.0, 0.0, 10.0])  # loves the last candidate
    ce_norm = dict(zip(ids(first), [0.0, 0.0, 1.0]))
    reranked = engine.rerank("q", first, "cross_encoder", limit=3)
    for r in reranked:
        d = r.doc["id"]
        assert math.isclose(r.score, CE_BLEND * ce_norm[d] + (1 - CE_BLEND) * first_norm[d])


def test_batch_rerank_drops_made_up_ids(engine, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda prompt: "[3, 999, 1, 3]")
    pool = engine.retrieve("q", "semantic", limit=4)
    assert ids(engine.rerank("q", pool, "batch", limit=5)) == [3, 1]


def test_individual_rerank_survives_bad_replies(engine, monkeypatch):
    replies = {"Grizzly Night": "9", "Ocean Deep": "not a number", "Bear Hug": "4.5", "Paris Heist": "1"}
    monkeypatch.setattr(llm, "generate", lambda p: next(v for k, v in replies.items() if k in p))
    pool = engine.retrieve("q", "semantic", limit=4)
    result = engine.rerank("q", pool, "individual", limit=4)
    assert ids(result) == [1, 4, 2, 3]
    assert result[-1].score == 0.0


def test_expand_appends_terms_rewrite_replaces(engine, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda prompt: "grizzly woods")
    assert engine.enhance("bear movie", "expand") == "bear movie grizzly woods"
    assert engine.enhance("bear movie", "rewrite") == "grizzly woods"
    assert engine.enhance("bear movie", None) == "bear movie"


def test_missing_api_key_raises_clear_error(monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm.client.cache_clear()
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        llm.client()
    llm.client.cache_clear()


def test_format_docs_numbers_results_for_citations():
    docs = format_docs([Result(MOVIES[0], 1.0), Result(MOVIES[1], 0.5)])
    assert docs.startswith("[1] Grizzly Night: ") and "\n\n[2] Paris Heist: " in docs


# --- evaluation ---

def test_metrics():
    m = metrics([5, 1, 9], {1}, k=3)
    assert m["MRR"] == 0.5 and m["R@k"] == 1.0 and math.isclose(m["P@k"], 1 / 3)
    assert math.isclose(m["nDCG@k"], 1 / math.log2(3))
    assert metrics([5, 6], {1}, k=2) == {"P@k": 0.0, "R@k": 0.0, "MRR": 0.0, "nDCG@k": 0.0}


# --- packaged data ---

def test_packaged_data_is_clean_and_consistent():
    movies = load_movies()
    assert len(movies) == 5000 and len({m["id"] for m in movies}) == 5000
    assert not any(re.search(r"\\u[0-9a-fA-F]{4}", m["title"] + m["description"]) for m in movies)

    class _Engine:  # load_cases only needs .movies
        pass

    _Engine.movies = movies
    assert len(load_cases("tot", _Engine)) == 138
    assert len(load_cases("golden", _Engine)) == 10


# --- CLI / TUI helpers ---

def test_cli_help_runs():
    out = subprocess.run([sys.executable, "-m", "feelnima.cli", "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "feelnima" in out.stdout


def test_tui_helpers():
    assert short("A very long movie title", 10) == "A very lo…"
    assert short("Short", 10) == "Short"
    assert score_bar(1.0, 0.0, 1.0).plain.startswith("█" * 12)
    assert score_bar(0.0, 0.0, 1.0).plain.startswith("█")  # floor keeps the weakest bar visible


def test_render_answer_formats_markdown_and_highlights_citations():
    from rich.console import Console

    console = Console(width=100, color_system="truecolor")
    md = render_answer("- **Battleship:** Alien invasion [1].\n- **War of the Worlds:** Martians [2, 3].")
    lines = console.render_lines(md, console.options, pad=False)
    rendered = "\n".join("".join(seg.text for seg in line) for line in lines)
    assert not rendered.startswith("\n")
    assert "**" not in rendered
    assert "• Battleship:" in rendered
    assert "[1]" in rendered and "[2, 3]" in rendered
    styled = {seg.text: str(seg.style) for line in lines for seg in line}
    assert "bold" in styled["[1]"] and "bold" in styled["[2, 3]"]


def test_answer_prompts_have_no_feelnima_intro():
    for style, prompt in llm.ANSWER.items():
        assert "feelnima" not in prompt.lower(), f"brand intro/outro leaked into {style!r} prompt"
