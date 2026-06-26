from sentence_transformers import SentenceTransformer
from lib.search_utils import CACHE_PATH,load_data
import numpy as np

class SemanticSearch():
  def __init__(self):
    self.model = SentenceTransformer('all-MiniLM-L6-v2')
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
    return self.model.encode([text])[0]

  def search(self, query, limit):
    if self.embeddings is None or self.documents is None:
      raise RuntimeError("Embeddings not loaded. Call load_embeddings() first.")
    query_embedding = self.generate_embedding(query)
    similarities = []
    for idx, emb in enumerate(self.embeddings):
      similarities.append((cosine_similarity(emb, query_embedding), self.documents[idx]["title"]))
    return sorted(similarities, key=lambda x: x[0], reverse=True)[:limit]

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
