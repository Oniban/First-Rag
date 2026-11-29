"""Slow tests against the real 5,000-movie engine and models.

They need the built indexes, so they are skipped until `feelnima build` (or a first run) has created the
cache. Run them on a machine with a GPU: `uv run pytest`.
"""
import asyncio

import pytest

from feelnima.semantic import SemanticIndex

pytestmark = pytest.mark.skipif(not SemanticIndex.meta_path.exists(), reason="indexes not built; run `feelnima build`")

QUERY = "a boy and a man hide in a shed from flying metal balls with blades"


@pytest.fixture(scope="module")
def engine():
    from feelnima.engine import Engine

    return Engine()


@pytest.mark.parametrize("mode", ["bm25", "semantic", "weighted", "rrf"])
def test_every_mode_returns_ranked_results(engine, mode):
    results = engine.retrieve("bear attack wilderness", mode, limit=5)
    scores = [r.score for r in results]
    assert len(results) == 5 and scores == sorted(scores, reverse=True) and scores[0] > 0


def test_hybrid_uses_both_retrievers(engine):
    assert any(r.bm25_rank and r.sem_rank for r in engine.retrieve("bear attack wilderness", "weighted", limit=5))


def test_cross_encoder_rerank(engine):
    _, results = engine.search("bear attack wilderness", rerank="cross_encoder", limit=3)
    assert len(results) == 3


def test_tui_end_to_end(monkeypatch):
    """Drive the real TUI headlessly: search, compare view, reranker, and answer with no API key."""
    import dotenv

    from feelnima import llm
    from feelnima.tui import FeelnimaApp

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm.client.cache_clear()

    async def wait_for(pred, timeout=300):
        for _ in range(int(timeout / 0.25)):
            if pred():
                return
            await asyncio.sleep(0.25)
        raise TimeoutError

    async def run():
        app = FeelnimaApp()
        async with app.run_test(size=(150, 44)) as pilot:
            await wait_for(lambda: app.engine is not None)
            await pilot.click("#query")
            await pilot.press(*QUERY, "enter")
            await wait_for(lambda: bool(app.results))
            await app.workers.wait_for_complete()
            assert len(app.results) == 10

            await pilot.press("escape", "c")
            await wait_for(lambda: app.compare_query == QUERY)
            await app.workers.wait_for_complete()

            await pilot.press("c", "r", "a")  # back, cross-encoder on, answers on (no key -> error, no crash)
            await asyncio.sleep(0.5)
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "GEMINI_API_KEY" in str(app.query_one("#answer").render())

    asyncio.run(run())
    llm.client.cache_clear()
