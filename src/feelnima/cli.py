import argparse
import sys

from .engine import DEFAULT_ALPHA, ENHANCERS, MODES, RERANKERS, STYLES, Engine, Result
from .evaluate import DATASETS, evaluate, load_cases, to_markdown
from .keyword import InvertedIndex
from .paths import FINGERPRINT_PATH
from .semantic import SemanticIndex


def print_results(results: list[Result]) -> None:
    for i, r in enumerate(results, 1):
        print(f"{i:>2}. ({r.doc['id']}) {r.title}  {r.score:.4f}  "
              f"[bm25 #{r.bm25_rank or '-'} | sem #{r.sem_rank or '-'}]")


def main() -> None:
    parser = argparse.ArgumentParser(prog="feelnima", description="Hybrid RAG movie search (no command opens the TUI)")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("build", help="Rebuild the keyword index and chunk embeddings")

    ev = sub.add_parser("eval", help="Score every retrieval method on a labelled dataset")
    ev.add_argument("--dataset", choices=DATASETS, default="tot")
    ev.add_argument("-k", type=int, default=10, help="cutoff for P/R/MRR/nDCG")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("query")
    common.add_argument("--mode", choices=MODES, default=MODES[0])
    common.add_argument("--limit", type=int, default=5)
    common.add_argument("-k", type=int, default=60, help="RRF constant")
    common.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="BM25 weight in weighted mode")
    common.add_argument("--enhance", choices=ENHANCERS)
    common.add_argument("--rerank", choices=RERANKERS)
    common.add_argument("--judge", action="store_true", help="LLM-grade each result 0-3")

    sub.add_parser("search", parents=[common], help="Retrieve movies")
    ask = sub.add_parser("ask", parents=[common], help="Retrieve, then generate an answer")
    ask.add_argument("--style", choices=STYLES, default="rag")

    args = parser.parse_args()

    if args.command is None:
        from .tui import run_tui  # lazy: keeps plain CLI commands fast

        run_tui()
        return

    if args.command == "build":
        for p in (InvertedIndex.path, SemanticIndex.emb_path, SemanticIndex.meta_path,
                  SemanticIndex.index_path, FINGERPRINT_PATH):
            p.unlink(missing_ok=True)
        engine = Engine()
        print(f"Indexed {len(engine.movies)} movies, {engine.semantic.num_chunks} chunks")
        return

    if args.command == "eval":
        engine = Engine()
        rows = evaluate(engine, args.dataset, args.k)
        print(to_markdown(rows, args.k, args.dataset, len(load_cases(args.dataset, engine))))
        return

    engine = Engine()
    query, results = engine.search(args.query, args.mode, args.limit, args.k, args.alpha, args.enhance, args.rerank)
    if query != args.query:
        print(f"Searched as: {query}\n")
    print_results(results)

    if args.judge:
        print("\nLLM relevance (0-3):")
        for r, grade in zip(results, engine.judge(query, results)):
            print(f"  {grade}  {r.title}")

    if args.command == "ask":
        print()
        for text in engine.answer(args.query, results, args.style):
            print(text, end="", flush=True)
        print()


def run() -> None:
    sys.stdout.reconfigure(errors="replace")  # e.g. Windows output redirected to a cp1252 file
    try:
        main()
    except RuntimeError as e:  # e.g. missing GEMINI_API_KEY
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    run()
