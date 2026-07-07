#!/usr/bin/env python3
import argparse
from lib.semantic_search import (verify_model,embed_text,verify_embeddings,embed_query_text,search_cmd,chunk_text,semantic_chunking,embed_chunks,search_chunked_cmd)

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
  search_parser.add_argument(
      "--limit",
      type=int,
      default=5,
      help="Maximum number of results"
  )

  chunk_parser = subparsers.add_parser("chunk")
  chunk_parser.add_argument("text", type=str, help="Text to be chunked")

  chunk_parser.add_argument(
      "--chunk-size",
      type=int,
      nargs='?',
      default=200,
      help="Maximum number of words per chunk (default: 200)"
  )
  chunk_parser.add_argument(
      "--overlap",
      type=int,
      nargs='?',
      default=0,
      help="Number of overlapping words between consecutive chunks (default: 0)"
  )

  semantic_chunk_parser = subparsers.add_parser("semantic_chunk")
  semantic_chunk_parser.add_argument("text",type=str)

  semantic_chunk_parser.add_argument(
      "--max-chunk-size",
      type=int,
      nargs='?',
      default=4,
      help="Maximum number of words per chunk (default: 200)"
  )

  semantic_chunk_parser.add_argument(
      "--overlap",
      type=int,
      nargs='?',
      default=0,
      help="Number of overlapping words between consecutive chunks (default: 0)"
  )
  embed_chunks_parser = subparsers.add_parser("embed_chunks")

  search_chunked = subparsers.add_parser("search_chunked")

  search_chunked.add_argument("query",type=str)
  search_chunked.add_argument(
      "--limit",
      type=int,
      default=5,
      help="Maximum number of results"
  )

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
      results = search_cmd(args.query, args.limit)
      for index, (score, id, title) in enumerate(results, 1):
        print(f"{index}. {id} {title} - {score:.2f}")
    case "chunk":
      text = chunk_text(args.text,args.chunk_size,args.overlap)
      print(text)
    case "semantic_chunk":
      text = semantic_chunking(args.text,args.max_chunk_size,args.overlap)
      print(text)
    case "embed_chunks":
      length = embed_chunks()
      print(f"Generated {length} chunked embeddings")
    case "search_chunked":
      results = search_chunked_cmd(args.query,args.limit)
      for i,result in enumerate(results):
        print(f"\n{i+1}. {result['title']} (score: {result['score']:.4f})")
        print(f"{result['document']}...")
    case _:
      parser.print_help()

if __name__ == "__main__":
    main()




