# Run: uv run python tests/test_engine.py
from feelnima.engine import Engine
from feelnima.keyword import tokenize
from feelnima.semantic import semantic_chunking


def test_tokenize_drops_stopwords_before_stemming():
    assert tokenize("This is the movie") == ["movi"]


def test_chunking_overlaps():
    assert semantic_chunking("A. B. C. D. E.", max_chunk_size=2, overlap=1) == ["A. B.", "B. C.", "C. D.", "D. E."]


def test_every_mode_returns_ranked_results(engine):
    for mode in ("bm25", "semantic", "weighted", "rrf"):
        results = engine.retrieve("bear attack wilderness", mode, limit=5)
        scores = [r.score for r in results]
        assert len(results) == 5 and scores == sorted(scores, reverse=True), mode
        assert scores[0] > 0, mode


def test_rrf_uses_both_retrievers(engine):
    top = engine.retrieve("bear attack wilderness", "rrf", limit=5)
    assert any(r.bm25_rank and r.sem_rank for r in top)


def test_cross_encoder_rerank(engine):
    _, results = engine.search("bear attack wilderness", rerank="cross_encoder", limit=3)
    assert len(results) == 3


if __name__ == "__main__":
    test_tokenize_drops_stopwords_before_stemming()
    test_chunking_overlaps()
    e = Engine()
    test_every_mode_returns_ranked_results(e)
    test_rrf_uses_both_retrievers(e)
    test_cross_encoder_rerank(e)
    print("ok")
