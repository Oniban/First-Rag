from nltk.stem import PorterStemmer
from lib.search_utils import (load_data,load_words,CACHE_PATH)
from collections import (defaultdict,Counter)
from lib.constants import *
import string,os,pickle,math

stemmer = PorterStemmer()

class InvertedIndex():
  def __init__(self):
    self.index = defaultdict(set) # token: {docid1,docid2,docid3}
    self.docmap = {} # map document id to the document
    self.tf = {} # {doc_id : {Counter} }
    self.doc_lengths = {}
    self.index_path = CACHE_PATH/'index.pkl'
    self.docmap_path = CACHE_PATH/'docmap.pkl'
    self.tf_path = CACHE_PATH/'tf.pkl'
    self.doclength_path = CACHE_PATH/'doc_lengths.pkl'

  # constructs index,tf,doclength
  def __add_document(self,doc_id,text):
    tokens = tokenizer(text)
    for token in tokens:
      self.index[token].add(doc_id)
    self.tf[doc_id]=Counter(tokens)
    self.doc_lengths[doc_id]=len(tokens)

  # gets avg doc length
  def __get_avg_doc_length(self):
    if not hasattr(self, '_avg_doc_length') or self._avg_doc_length is None: # CACHING AVG DOC LENGTH
      if not self.docmap:
        return 0.0
      total_length = sum(self.doc_lengths.get(f"{doc_id}", 0) for doc_id in self.docmap)
      self._avg_doc_length = total_length / len(self.docmap)
    return self._avg_doc_length

  # BM 25 UTILITY METHODS
  def get_bm25_idf(self, term):
    term = single_tokenizer(term)
    total_doc_count = len(self.docmap)
    term_match_doc_count = len(self.index.get(term, set()))
    return math.log((total_doc_count - term_match_doc_count + 0.5) / (term_match_doc_count + 0.5) + 1)

  def get_bm25_tf(self, doc_id, term, k1=BM25_K1,b=BM25_B):
    doc_length = self.doc_lengths.get(doc_id, 0)
    avg_doc_length = self.__get_avg_doc_length()

    length_norm = 1 - b + b * (doc_length / avg_doc_length)
    tf = self.tf.get(doc_id, {}).get(term, 0)

    tf = (tf * (k1 + 1)) / (tf + k1 * length_norm) #implemented saturation and length normalization
    return tf

  # BM25 SEARCH
  def bm25_search(self,query,limit):
    tokens = tokenizer(query)
    # Pre‑compute IDF for each query token
    idf_values = {token: self.get_bm25_idf(token) for token in tokens}

    # Get only documents that contain at least one query token
    candidate_doc_ids = set()
    for token in tokens:
        candidate_doc_ids.update(self.index.get(token, set()))

    scores = {}
    for doc_id in candidate_doc_ids:
        total = 0
        for token in tokens:
            tf_component = self.get_bm25_tf(doc_id, token)
            total += idf_values[token] * tf_component
        scores[doc_id] = total

    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return dict(sorted_items[:limit])

  # UTILITY METHODS
  def build(self):
    movies = load_data()
    for movie in movies:
       doc_id = movie["id"]
       self.__add_document(doc_id, f"{movie['title']}{movie['description']}")
       self.docmap[doc_id] = movie

  def save(self):
    os.makedirs(CACHE_PATH,exist_ok=True)
    with open(self.index_path,"wb") as f:
      pickle.dump(self.index,f)
    with open(self.docmap_path,"wb") as f:
      pickle.dump(self.docmap,f)
    with open(self.tf_path,"wb") as f:
      pickle.dump(self.tf,f)
    with open(self.doclength_path,"wb") as f:
      pickle.dump(self.doc_lengths,f)


  def load(self):
    try:
        with open(self.index_path, "rb") as f:
            self.index = pickle.load(f)

        with open(self.docmap_path, "rb") as f:
            self.docmap = pickle.load(f)

        with open(self.tf_path, "rb") as f:
            self.tf = pickle.load(f)

        with open(self.doclength_path, "rb") as f:
            self.doc_lengths = pickle.load(f)

    except FileNotFoundError as e:
        raise RuntimeError(f"Required cache file is missing: {e.filename}") from e
# BUILD CACHE
def build_cmd():
  idx = InvertedIndex()
  idx.build()
  idx.save()

# QUERY PROCESSING FUNCTIONS
def text_processing(text):
  text=text.lower()
  text=text.translate(str.maketrans("","",string.punctuation))
  return text

def tokenizer(text):
  stop_words = load_words()
  stop_words = {text_processing(word) for word in stop_words}
  text = text_processing(text)
  tokens = text.split()
  tokens = [stemmer.stem(token) for token in tokens if token]
  return [token for token in tokens if token not in stop_words]

def single_tokenizer(text):
  tokens = tokenizer(text)
  return tokens[0] if tokens else ''
# BM25 UTILITY FUNCTIONS
def bm25_idf_cmd(term):
   idx = InvertedIndex()
   idx.load()
   bm25 = idx.get_bm25_idf(term)
   return bm25

def bm25_tf_cmd(doc_id,term,k1=BM25_K1,b=BM25_B):
  idx = InvertedIndex()
  idx.load()
  term = single_tokenizer(term)
  bm25_tf = idx.get_bm25_tf(doc_id,term)
  return bm25_tf

# BM25 SEARCH
def bm25search_cmd(query, limit=5):
    idx = InvertedIndex()
    idx.load()
    scores = idx.bm25_search(query,limit)
    # Sort by score descending
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for doc_id, bm25_score in sorted_items[:limit]:
        title = idx.docmap[doc_id]["title"]   # doc_id is int, works
        results.append((doc_id, bm25_score, title))
    return results
# NORMAL SEARCH
def search_cmd(query, n_commands):
  idx = InvertedIndex()
  idx.load()
  results = []
  seen = set()
  query_tokens = tokenizer(query)
  for token in query_tokens:
      if token in idx.index:
          doc_ids = idx.index[token]
          for doc_id in sorted(doc_ids):
              if doc_id not in seen:
                  seen.add(doc_id)
                  results.append(idx.docmap[doc_id]["title"])
                  if len(results) == n_commands:
                      return results
  return results


