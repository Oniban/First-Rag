from nltk.stem import PorterStemmer
from lib.search_utils import load_data
from lib.search_utils import load_words
import string

stemmer = PorterStemmer()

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


