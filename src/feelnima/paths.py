import hashlib
import json
from pathlib import Path

from platformdirs import user_cache_dir

# Data ships inside the package, so an installed `feelnima` works from any directory.
DATA_DIR = Path(__file__).parent / "data"
DATA_PATH = DATA_DIR / "movies.json"
STOPWORDS_PATH = DATA_DIR / "stopwords.txt"
GOLDEN_PATH = DATA_DIR / "golden_dataset.json"
TOT_PATH = DATA_DIR / "tot_benchmark.json"
# Generated indexes: ~/.cache/feelnima, %LOCALAPPDATA%\feelnima\Cache, ~/Library/Caches/feelnima
CACHE_PATH = Path(user_cache_dir("feelnima", appauthor=False))


def load_movies() -> list[dict]:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))["movies"]


def load_stopwords() -> list[str]:
    return STOPWORDS_PATH.read_text(encoding="utf-8").splitlines()


def load_golden() -> list[dict]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["test_cases"]


def corpus_fingerprint(movies: list[dict]) -> str:
    """Changes whenever any movie changes, so caches built from older data get rebuilt."""
    blob = json.dumps(movies, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
