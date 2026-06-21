from lib.search_utils import load_data
import string

def text_processing(text):
    text=text.lower()
    for char in text:
      if char in string.punctuation:
        text=text.replace(char,"")
    return text

def search_cmd(query,n_commands):
  movies = load_data()
  results=[]
  processed_query = text_processing(query)
  for movie in movies:
    original_title = movie["title"]
    processed_title = text_processing(original_title)
    if processed_query in processed_title:
        results.append(original_title)
  return results[:n_commands]


