from nltk.stem import PorterStemmer
from lib.search_utils import (load_data,load_words,CACHE_PATH)
from collections import defaultdict
import string,os,pickle

stemmer = PorterStemmer()

class InvertedIndex():
  def __init__(self):
    self.index = defaultdict(set) # token: {docid1,docid2,docid3}
    self.docmap = {} # map document id to the document
    self.index_path = CACHE_PATH/'index.pkl'
    self.docmap_path = CACHE_PATH/'docmap.pkl'

  def __add_document(self,doc_id,text):
     tokens = tokenizer(text) #should I text process this
     for token in tokens:
       self.index[f"{token}"].add(doc_id)

  def get_documents(self,token) -> list:
     return sorted(list(self.index[f"{token}"]))

  def build(self):
    movies = load_data()
    for movie in movies:
       self.__add_document(movie["id"],f"{movie["title"]}{movie["description"]}")
       self.docmap[movie["id"]] = movie

  def save(self):
    os.makedirs(CACHE_PATH,exist_ok=True)
    with open(self.index_path,"wb") as f:
      pickle.dump(self.index,f)
    with open(self.docmap_path,"wb") as f:
      pickle.dump(self.docmap,f)

def build_cmd():
  idx = InvertedIndex()
  idx.build()
  idx.save()
  ids = idx.get_documents("merida")
  print(f"First document for token 'merida' = {ids[0]}")

def text_processing(text):
    text=text.lower()
    text=text.translate(str.maketrans("","",string.punctuation))
    return text

def tokenizer(text):
   tokens = text.split()
   tokens = [stemmer.stem(token) for token in tokens if token]
   return tokens

def matching_token(title_tokens,query_tokens):
  for token in query_tokens:
    for _token in title_tokens:
       if token in _token:
          return True
  return False

def rm_stop(tokens):
  words = load_words()
  words = [text_processing(word) for word in words]
  for word in words:
    for token in tokens:
        if word==token:
          tokens.remove(word)
  return tokens

def search_cmd(query,n_commands):
  movies = load_data()
  results=[]
  query = text_processing(query)
  for movie in movies:
    movie_title = text_processing(movie["title"])
    title_tokens = rm_stop(tokenizer(movie_title))
    query_tokens = rm_stop(tokenizer(query))
    if matching_token(title_tokens,query_tokens):  #matching logic
       results.append(movie["title"])
  return results[:n_commands]


