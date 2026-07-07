import argparse
from lib.hybrid_search import (normalize,hybrid_search,rrf_search_cmd)

def main():
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("norm", help="Normalize a list of hybrid search scores")

    # Add the scores argument. 'nargs="+"' allows one or more values space-separated.
    normalize_parser.add_argument(
        "scores",
        type=float,
        nargs="+",
        help="List of scores to normalize (separated by spaces)",
    )

    hybrid_search_parser = subparsers.add_parser("hybrid_search")
    hybrid_search_parser.add_argument("query",type=str)
    hybrid_search_parser.add_argument(
      "--alpha",
      type=float,
      default=0.5,
    )
    hybrid_search_parser.add_argument(
      "--limit",
      type=int,
      default=5,
      help="Maximum number of results"
    )

    rrf_search_parser = subparsers.add_parser("rrf_search")
    rrf_search_parser.add_argument("query",type=str)
    rrf_search_parser.add_argument(
      "-k",
      type=int,
      default=60,
    )
    rrf_search_parser.add_argument(
      "--limit",
      type=int,
      default=5,
      help="Maximum number of results"
    )
    rrf_search_parser.add_argument(
    "--enhance",
    type=str,
    choices=["spell","rewrite","expand"],
    help="Query enhancement method",
    )
    rrf_search_parser.add_argument(
    "--rerank_method",
    type=str,
    choices=["individual","batch","cross_encoder"],
    help="re ranking results",
)
    rrf_search_parser.add_argument(
    "--evaluate",
    type=str,
    help="evaluating results",
)
    args = parser.parse_args()

    match args.command:
        case "norm":
            normalized_scores = normalize(args.scores)
            print(f"Original scores:   {args.scores}")
            print(f"Normalized scores: {[round(s, 4) for s in normalized_scores]}")
        case "hybrid_search":
          results = hybrid_search(args.query,args.alpha,args.limit)
          for doc_id in results:
              print(f"({doc_id}) {results[doc_id][0]['title']} {results[doc_id][3]:.4f}")
        case "rrf_search":
          results = rrf_search_cmd(args.query,args.k,args.limit,args.enhance,args.rerank_method,args.evaluate)
          if args.rerank_method == "batch":
            for doc_id in results:
              print(f"({doc_id}) {results[doc_id][1]} Ranking:{results[doc_id][2]}")
          else:
            for doc_id in results:
              print(f"({doc_id}) {results[doc_id][0]['title']} {results[doc_id][3]:.4f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
