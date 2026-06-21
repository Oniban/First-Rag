from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT/'data'/'movies.json'

def load_data() -> list[dict]:
    with open(DATA_PATH, "r") as f:
      d = json.load(f)
    return d["movies"]
