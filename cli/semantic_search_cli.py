import argparse
from lib.semantic_search import (verify_model,embed_text,verify_embeddings,embed_query_text,search)
def main():
  parser = argparse.ArgumentParser(description="Semantic Search CLI")
  subparsers = parser.add_subparsers(dest="command", help="Available commands") #this stores search,build in args.command

  verify_parser = subparsers.add_parser("verify", help="verify model")

  embedding_parser = subparsers.add_parser("embed", help="embed text")
  embedding_parser.add_argument("text",type=str,help="enter text that you want to embed")

  verify_embeddings_parser = subparsers.add_parser("verify_embeddings", help="verifies embeddings")

  embed_query_parser = subparsers.add_parser("embed_query", help="embeds user's query")
  embed_query_parser.add_argument("query",type=str,help="enter query that you want to embed")

  search_parser = subparsers.add_parser("search")
  search_parser.add_argument("query",type=str)
  args = parser.parse_args()

  match args.command:
    case "verify":
      verify_model()
    case "embed":
      embed_text(args.text)
    case "verify_embeddings":
      verify_embeddings()
    case "embed_query":
      embed_query_text(args.query)
    case "search":
      results = search(args.query)
      counter=1
      for score,title in results:
        print(f"{counter}. {title} - {score:.2f}")
        counter+=1
    case _:
      parser.print_help()

if __name__ == "__main__":
    main()
