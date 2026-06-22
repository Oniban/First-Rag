#!/usr/bin/env python3
import argparse
from lib.keyword_search import (search_cmd,build_cmd)
def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser = subparsers.add_parser("build", help="Build the Inverted Index Map")

    args = parser.parse_args()

    match args.command:
        case "search":
            results = search_cmd(args.query,5)

            for index,result in enumerate(results):
                print(f"{index+1}. {result}")

        case "build":
            build_cmd()
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
