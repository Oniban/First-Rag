from nltk.stem import PorterStemmer
from lib.search_utils import (load_data,load_words,CACHE_PATH)
from collections import (defaultdict,Counter)
import string,os,pickle

stemmer = PorterStemmer()

class InvertedIndex():
  def __init__(self):
    self.index = defaultdict(set) # token: {docid1,docid2,docid3}
    self.docmap = {} # map document id to the document
    self.tf = {} # {doc_id : {Counter} }
    self.index_path = CACHE_PATH/'index.pkl'
    self.docmap_path = CACHE_PATH/'docmap.pkl'
    self.tf_path = CACHE_PATH/'tf.pkl'

  def __add_document(self,doc_id,text):
    tokens = tokenizer(text)
    for token in tokens:
      self.index[f"{token}"].add(doc_id)
    self.tf[f"{doc_id}"]=Counter(tokens)

  def get_tf(self, doc_id, term):
    if doc_id in self.index.get(term, set()):
        return self.tf[str(doc_id)].get(str(term), 0) #.get prevents the code to stop if KeyError
    return 0

  def get_documents(self,token) -> list:
     return sorted(list(self.index[f"{token}"]))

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

  def load(self):
      try:
          with open(self.index_path, "rb") as f:
              self.index = pickle.load(f)

          with open(self.docmap_path, "rb") as f:
              self.docmap = pickle.load(f)

          with open(self.tf_path, "rb") as f:
             self.tf = pickle.load(f)

      except FileNotFoundError as e:
          raise RuntimeError(f"Required cache file is missing: {e.filename}") from e

def build_cmd():
  idx = InvertedIndex()
  idx.build()
  idx.save()

def text_processing(text):
    text=text.lower()
    text=text.translate(str.maketrans("","",string.punctuation))
    return text

def tokenizer(text):
   text = text_processing(text)
   tokens = text.split()
   tokens = [stemmer.stem(token) for token in tokens if token]
   tokens = rm_stop(tokens)
   return tokens

def rm_stop(tokens):
    stop_words = load_words()
    stop_words = {text_processing(word) for word in stop_words}   # set for fast lookup
    return [token for token in tokens if token not in stop_words]

def tf_cmd(doc_id,term):
  term = tokenizer(term)
  idx = InvertedIndex()
  idx.load()
  if not term:
    return 0
  return idx.get_tf(doc_id, term[0])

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


