#!/usr/bin/env python3
import argparse
from lib.keyword_search import (search_cmd,build_cmd,tf_cmd)
def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands") #this stores search,build in args.command

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query") #this stores anything after search into args.query

    build_parser = subparsers.add_parser("build", help="Build the Inverted Index Map")

    tf_parser = subparsers.add_parser("tf",help="Find the term frequencies of a term")
    tf_parser.add_argument("doc_id",type=int,help="document id")
    tf_parser.add_argument("term",type=str,help="The term you will calculate the frequency")

    args = parser.parse_args()

    match args.command:
        case "search":
            results = search_cmd(args.query,5)
            for index,result in enumerate(results):
                print(f"{index+1}.{result}")
        case "build":
            build_cmd()
        case "tf":
            tf = tf_cmd(args.doc_id,args.term)
            print(f"The term frequency for {args.term} in {args.doc_id} is {tf}")
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
