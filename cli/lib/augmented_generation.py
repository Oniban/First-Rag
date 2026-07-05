from .hybrid_search import rrf_search_cmd
from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable not set")

client = genai.Client(api_key=api_key)

def generate(query,k,limit,method,evaluate,rerank):
  results = rrf_search_cmd(query, k, limit, method, rerank, evaluate)
  docs=""
  for doc_id,result in results.items():
    document, bm25_rank, semantic_rank, rrf_score = result
    doc = document.get("title", "") + document.get("document", "")
    docs+=doc

  res = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=f"""You are a RAG agent for Feelnima, a movie recommending service.
    Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.

    Dont answer in markdown i.e dont use **text** for any of your responses
    Answer in the following format: Feelnima found these movies for you: Provide a comprehensive answer that addresses the user's query.
    Query: {query}
    Documents:
    {docs}

    Answer:""" )

  aug_result = res.text

  return results,aug_result

