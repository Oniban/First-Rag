import json
from pathlib import Path

# ponytail: assumes a source checkout; ship data inside the package before `uv tool install` works
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "movies.json"
STOPWORDS_PATH = ROOT / "data" / "stopwords.txt"
GOLDEN_PATH = ROOT / "data" / "golden_dataset.json"
CACHE_PATH = ROOT / "cache"


def load_movies() -> list[dict]:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))["movies"]


def load_stopwords() -> list[str]:
    return STOPWORDS_PATH.read_text(encoding="utf-8").splitlines()


def load_golden() -> list[dict]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["test_cases"]
