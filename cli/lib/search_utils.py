from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT/'data'/'movies.json'
WORDS_PATH = PROJECT_ROOT/'data'/'stopwords.txt'
CACHE_PATH = PROJECT_ROOT/'cache'

def load_data() -> list[dict]:
  with open(DATA_PATH, "r") as f:
    d = json.load(f)
  return d["movies"]

def load_words():
  with open(WORDS_PATH,"r") as f:
    words=f.read().splitlines()
  return words

def load_golden_data() -> list[dict]:
  with open(DATA_PATH, "r") as f:
    d = json.load(f)
  return d["test_cases"]
