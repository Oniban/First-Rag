from sentence_transformers import SentenceTransformer
from lib.search_utils import CACHE_PATH,load_data
import numpy as np
import re,json
import torch

class SemanticSearch():
  def __init__(self):
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.model = SentenceTransformer('all-MiniLM-L6-v2', device=str(self.device))
    self.model.to(self.device)
    self.embeddings = None
    self.documents = None
    self.docmap = {}
    self.embedding_path = CACHE_PATH/'movie_embeddings.npy'

  def build_embeddings(self,documents): #documents -> [{},{}]
    self.documents = documents
    self.docmap={}
    movies = []
    for doc in documents:
      self.docmap[doc['id']]=doc
      movies.append(f"{doc['title']}: {doc['description']}")
    self.embeddings = self.model.encode(movies,show_progress_bar=True)
    np.save(self.embedding_path,self.embeddings)
    return self.embeddings

  def load_embeddings(self,documents):
    self.documents = documents
    self.docmap={}
    for doc in documents:
      self.docmap[doc['id']]=doc
    if self.embedding_path.exists():
      self.embeddings = np.load(self.embedding_path)
      if len(self.documents) == len(self.embeddings):
        return self.embeddings
    return self.build_embeddings(documents)

  def generate_embedding(self, text):
    if text is None or not text.strip():
      raise ValueError("Text cannot be empty or whitespace.")
    return self.model.encode([text], convert_to_numpy=True)[0]

  def search(self, query, limit):
    if self.embeddings is None or self.documents is None:
      raise RuntimeError("Embeddings not loaded. Call load_embeddings() first.")
    query_embedding = self.generate_embedding(query)
    similarities = []
    for idx, emb in enumerate(self.embeddings):
      similarities.append((cosine_similarity(emb, query_embedding),self.documents[idx]['id'],self.documents[idx]["title"]))
    return sorted(similarities, key=lambda x: x[0], reverse=True)[:limit]

class ChunkedSemanticSearch(SemanticSearch):
  def __init__(self, model_name= "all-MiniLM-L6-v2"):
    super().__init__()
    self.chunk_embeddings = []
    self.chunk_metadata = []
    self.chunk_embeddings_path = CACHE_PATH/'chunk_embeddings.npy'
    self.chunk_metadata_path = CACHE_PATH/'chunk_metadata.json'


  def build_chunk_embeddings(self,documents): #documents:list[dict]
    self.documents = documents
    self.docmap = {doc['id']: doc for doc in documents}
    chunks = [] # to hold each chunk (sentence)
    metadata = [] # to hold metadata about each chunk (sentence)

    for doc in documents:
      desc = doc.get("description", "")
      if not desc.strip():
        desc = "No Description"
      text = semantic_chunking(desc,max_chunk_size=4,overlap=1)
      for index,chunk in enumerate(text):
        chunks.append(chunk)
        metadata.append({"movie_idx":doc['id'],"chunk_idx":index+1,"total_chunks": len(text)})

    self.chunk_embeddings = self.model.encode(chunks, show_progress_bar=True)
    self.chunk_metadata = metadata

    np.save(self.chunk_embeddings_path,self.chunk_embeddings)
    with open(self.chunk_metadata_path,'w') as f:
      json.dump({"chunks": self.chunk_metadata, "total_chunks": len(chunks)}, f, indent=2)

    return self.chunk_embeddings

  def load_chunk_embeddings(self, documents):
    self.documents = documents
    self.docmap = {doc['id']: doc for doc in documents}

    if self.chunk_embeddings_path.exists() and self.chunk_metadata_path.exists():
        self.chunk_embeddings = np.load(self.chunk_embeddings_path)
        with open(self.chunk_metadata_path, 'r') as f:
            data = json.load(f)
            self.chunk_metadata = data["chunks"]   # extract the list
    else:
        self.chunk_embeddings = self.build_chunk_embeddings(documents)
    return self.chunk_embeddings

  def search(self, query, limit):
    if self.chunk_embeddings is None or self.documents is None:
      raise RuntimeError("Chunk embeddings not loaded. Call load_chunk_embeddings() first.")
    
    query_embedding = self.generate_embedding(query)
    # Group by movie_idx to find the max similarity score for each movie
    movie_scores = {}
    for idx, emb in enumerate(self.chunk_embeddings):
      score = cosine_similarity(emb, query_embedding)
      meta = self.chunk_metadata[idx]
      movie_id = meta["movie_idx"]
      if movie_id not in movie_scores or score > movie_scores[movie_id]:
        movie_scores[movie_id] = score
        
    results = []
    for movie_id, score in movie_scores.items():
      if movie_id in self.docmap:
        results.append((score, movie_id, self.docmap[movie_id]["title"]))
      
    return sorted(results, key=lambda x: x[0], reverse=True)[:limit]

  def search_chunks(self, query, limit) -> list[dict]:
    if self.chunk_embeddings is None or self.documents is None:
      raise RuntimeError("Chunk embeddings not loaded. Call load_chunk_embeddings() first.")
    
    query_embedding = self.generate_embedding(query)
    similarities = []
    for idx, emb in enumerate(self.chunk_embeddings):
      score = cosine_similarity(emb, query_embedding)
      similarities.append((score, idx))
      
    similarities.sort(key=lambda x: x[0], reverse=True)
    top_similarities = similarities[:limit]
    
    results = []
    for score, idx in top_similarities:
      meta = self.chunk_metadata[idx]
      movie_id = meta["movie_idx"]
      chunk_idx = meta["chunk_idx"]
      doc = self.docmap.get(movie_id)
      if not doc:
        continue
      
      desc = doc.get("description", "")
      if not desc.strip():
        desc = "No Description"
      chunks = semantic_chunking(desc, max_chunk_size=4, overlap=1)
      
      if 0 <= chunk_idx - 1 < len(chunks):
        chunk_text = chunks[chunk_idx - 1]
      else:
        chunk_text = desc
        
      results.append({
        "score": score,
        "title": doc["title"],
        "document": chunk_text
      })
    return results

def verify_embeddings():
  ss = SemanticSearch()
  movies = load_data()
  embeddings = ss.load_embeddings(movies)
  print(f"Number of docs:   {len(movies)}")
  print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def embed_query_text(query):
  ss = SemanticSearch()
  embedding = ss.generate_embedding(query)
  print(f"Query: {query}")
  print(f"First 3 dimensions: {embedding[:3]}")
  print(f"Shape: {embedding.shape}")

def embed_text(text):
  ss = SemanticSearch()
  embedding = ss.generate_embedding(text)
  print(f"Text: {text}")
  print(f"First 3 dimensions: {embedding[:3]}")
  print(f"Dimensions: {embedding.shape[0]}")

def verify_model():
  ss = SemanticSearch()
  model = ss.model
  print(f"Model loaded: {model}")
  print(f"Max sequence length: {model.max_seq_length}")

def cosine_similarity(vec1,vec2) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2) #returns the cosine angle bw 2 vectors

def search(query, limit=5):
  ss = SemanticSearch()
  movies = load_data()
  ss.load_embeddings(movies)
  return ss.search(query, limit)

def chunk_text(text, chunk_size=200, overlap=0):
  words = text.split()
  chunks = []
  step = chunk_size - overlap
  if step <= 0:
      raise ValueError("Overlap must be less than chunk size")
  for i in range(0, len(words), step):
      chunk = words[i:i + chunk_size]
      chunks.append(" ".join(chunk))
      if i + chunk_size >= len(words):
          break
  return chunks


def semantic_chunking(text,max_chunk_size,overlap):
  words = re.split(r"(?<=[.!?])\s+",text)
  chunks = []
  step = max_chunk_size - overlap
  if step <= 0:
      raise ValueError("Overlap must be less than chunk size")
  for i in range(0, len(words), step):
      chunk = words[i:i + max_chunk_size]
      chunks.append(" ".join(chunk))
      if i + max_chunk_size >= len(words):
          break
  return chunks

def embed_chunks():
  movies = load_data()
  css = ChunkedSemanticSearch()
  chunks_embeddings = css.load_chunk_embeddings(movies)
  return len(chunks_embeddings) if chunks_embeddings is not None else 0

def search_chunked_cmd(query, limit=5):
  css = ChunkedSemanticSearch()
  movies = load_data()
  css.load_chunk_embeddings(movies)
  return css.search_chunks(query, limit)

