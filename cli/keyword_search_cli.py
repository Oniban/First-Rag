#!/usr/bin/env python3
import argparse
from lib.constants import *
from lib.keyword_search import (search_cmd,build_cmd,bm25_idf_cmd,bm25_tf_cmd,bm25search_cmd)

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands") #this stores search,build in args.command

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query") #this stores anything after search into args.query

    build_parser = subparsers.add_parser("build", help="Build the Inverted Index Map")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs='?', default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs='?', default=BM25_B, help="Tunable BM25 b parameter")

    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    args = parser.parse_args()

    match args.command:
        case "search":
            results = search_cmd(args.query,5)
            for index,result in enumerate(results):
                print(f"{index+1}.{result}")
        case "build":
            build_cmd()
        case "bm25idf":
            bm25 = bm25_idf_cmd(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25:.2f}")
        case "bm25tf":
            bm25_sat = bm25_tf_cmd(args.doc_id,args.term)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25_sat:.2f}")
        case "bm25search":
            results = bm25search_cmd(args.query,5)
            for result in results:
                print(f"({result[0]}) {result[2]}- Score {result[1]:.2f}")
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
