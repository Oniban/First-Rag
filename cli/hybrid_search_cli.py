import argparse
from lib.hybrid_search import normalize
def main() -> None:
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

    args = parser.parse_args()

    match args.command:
        case "norm":
            normalized_scores = normalize(args.scores)
            print(f"Original scores:   {args.scores}")
            print(f"Normalized scores: {[round(s, 4) for s in normalized_scores]}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
