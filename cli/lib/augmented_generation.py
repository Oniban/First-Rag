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

def summarize(query,k,limit,method,evaluate,rerank):
  results = rrf_search_cmd(query, k, limit, method, rerank, evaluate)
  docs=""
  for doc_id,result in results.items():
    document, bm25_rank, semantic_rank, rrf_score = result
    doc = document.get("title", "") + document.get("document", "")
    docs+=doc

  res = client.models.generate_content(
  model="gemini-2.5-flash",
  contents=f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.
  The goal is to provide comprehensive information so that users know what their options are.
  Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
  Dont answer in markdown i.e dont use **text** for any of your responses
  This should be tailored to Hoopla users.Feelnima is a movie reccomending site.

  Query: {query}

  Search results:
  {docs}

  Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:""")

  aug_result = res.text

  return results,aug_result

def citation(query,k,limit,method,evaluate,rerank):
  results = rrf_search_cmd(query, k, limit, method, rerank, evaluate)
  docs=[]
  for doc_id,result in results.items():
    document, bm25_rank, semantic_rank, rrf_score = result
    docs.append(document.get("title", "") + document.get("document", ""))

  res = client.models.generate_content(
  model="gemini-2.5-flash",
  contents= f"""Answer the query below and give information based on the provided documents.
  The answer should be tailored to users of Feelnima is a movie reccomending site.
  If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

  Query: {query}

  Documents:
  {docs}

  Instructions:
  - Provide a comprehensive answer that addresses the query
  - Cite sources in the format [1], [2], etc. when referencing information
  - If sources disagree, mention the different viewpoints
  - If the answer isn't in the provided documents, say "I don't have enough information"
  - Be direct and informative

  Answer:""")

  aug_result = res.text

  return results,aug_result

def question(query,k,limit,method,evaluate,rerank):
  results = rrf_search_cmd(query, k, limit, method, rerank, evaluate)
  docs=""
  for doc_id,result in results.items():
    document, bm25_rank, semantic_rank, rrf_score = result
    doc = document.get("title", "") + document.get("document", "")
    docs+=doc

  res = client.models.generate_content(
  model="gemini-2.5-flash",
  contents=f"""Answer the user's question based on the provided movies that are available on Hoopla, a streaming service.

  Question: {query}

  Documents:
  {docs}

  Instructions:
  - Answer questions directly and concisely
  - Be casual and conversational
  - Don't be cringe or hype-y
  - Talk like a normal person would in a chat conversation

  Answer:""")

  aug_result = res.text

  return results,aug_result
