import argparse
from lib.augmented_generation import (generate,summarize,question)
def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser("rag", help="Perform RAG (search + generate answer)")
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    rag_parser.add_argument(
      "-k",
      type=int,
      default=60,
    )
    rag_parser.add_argument(
      "--limit",
      type=int,
      default=5,
      help="Maximum number of results"
    )
    rag_parser.add_argument(
    "--enhance",
    type=str,
    choices=["spell","rewrite","expand"],
    help="Query enhancement method",
    )
    rag_parser.add_argument(
    "--rerank_method",
    type=str,
    choices=["individual","batch","cross_encoder"],
    help="re ranking results",
    )
    rag_parser.add_argument(
    "--evaluate",
    type=str,
    help="evaluating results",
    )

    summarize_parser = subparsers.add_parser("summarize", help="Summarize Results")
    summarize_parser.add_argument("query", type=str, help="Search query for summarizing")
    summarize_parser.add_argument(
      "--limit",
      type=int,
      default=5,
      help="Maximum number of results"
    )
    summarize_parser.add_argument(
      "-k",
      type=int,
      default=60,
    )
    summarize_parser.add_argument(
    "--enhance",
    type=str,
    choices=["spell","rewrite","expand"],
    help="Query enhancement method",
    )
    summarize_parser.add_argument(
    "--rerank_method",
    type=str,
    choices=["individual","batch","cross_encoder"],
    help="re ranking results",
    )
    summarize_parser.add_argument(
    "--evaluate",
    type=str,
    help="evaluating results",
    )

    citation_parser = subparsers.add_parser("citation", help="citate your results")
    citation_parser.add_argument("query", type=str, help="Search query for citating")
    citation_parser.add_argument(
      "--limit",
      type=int,
      default=5,
      help="Maximum number of results"
    )
    citation_parser.add_argument(
      "-k",
      type=int,
      default=60,
    )
    citation_parser.add_argument(
    "--enhance",
    type=str,
    choices=["spell","rewrite","expand"],
    help="Query enhancement method",
    )
    citation_parser.add_argument(
    "--rerank_method",
    type=str,
    choices=["individual","batch","cross_encoder"],
    help="re ranking results",
    )
    citation_parser.add_argument(
    "--evaluate",
    type=str,
    help="evaluating results",

    )
    question_parser = subparsers.add_parser("question", help="answer your question")
    question_parser.add_argument("query", type=str)
    question_parser.add_argument(
      "--limit",
      type=int,
      default=5,
      help="Maximum number of results"
    )
    question_parser.add_argument(
      "-k",
      type=int,
      default=60,
    )
    question_parser.add_argument(
    "--enhance",
    type=str,
    choices=["spell","rewrite","expand"],
    help="Query enhancement method",
    )
    question_parser.add_argument(
    "--rerank_method",
    type=str,
    choices=["individual","batch","cross_encoder"],
    help="re ranking results",
    )
    question_parser.add_argument(
    "--evaluate",
    type=str,
    help="evaluating results",
    )

    args = parser.parse_args()

    match args.command:
        case "rag":
            results,aug_result = generate(args.query,args.k,args.limit,args.enhance,args.evaluate,args.rerank_method)
            if args.rerank_method == "batch":
                for doc_id in results:
                    print(f"({doc_id}) {results[doc_id][1]} Ranking:{results[doc_id][2]}")
                print()
                print(aug_result)
            else:
                for doc_id in results:
                    print(f"({doc_id}) {results[doc_id][0]['title']} {results[doc_id][3]:.4f}")
                print()
                print(aug_result)
        case "summarize":
            results,aug_result = summarize(args.query,args.k,args.limit,args.enhance,args.evaluate,args.rerank_method)
            if args.rerank_method == "batch":
                for doc_id in results:
                    print(f"({doc_id}) {results[doc_id][1]} Ranking:{results[doc_id][2]}")
                print()
                print(aug_result)
            else:
                for doc_id in results:
                    print(f"({doc_id}) {results[doc_id][0]['title']} {results[doc_id][3]:.4f}")
                print()
                print(aug_result)
        case "citation":
            results,aug_result = summarize(args.query,args.k,args.limit,args.enhance,args.evaluate,args.rerank_method)
            if args.rerank_method == "batch":
                for doc_id in results:
                    print(f"({doc_id}) {results[doc_id][1]} Ranking:{results[doc_id][2]}")
                print()
                print(aug_result)
            else:
                for doc_id in results:
                    print(f"({doc_id}) {results[doc_id][0]['title']} {results[doc_id][3]:.4f}")
                print()
                print(aug_result)
        case "question":
            results,aug_result = question(args.query,args.k,args.limit,args.enhance,args.evaluate,args.rerank_method)
            if args.rerank_method == "batch":
                for doc_id in results:
                    print(f"({doc_id}) {results[doc_id][1]} Ranking:{results[doc_id][2]}")
                print()
                print(aug_result)
            else:
                for doc_id in results:
                    print(f"({doc_id}) {results[doc_id][0]['title']} {results[doc_id][3]:.4f}")
                print()
                print(aug_result)

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
