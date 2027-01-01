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


FINGERPRINT_PATH = CACHE_PATH / "fingerprint.json"


def load_movies() -> list[dict]:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))["movies"]


def load_movies_with_fingerprint() -> tuple[list[dict], str]:
    """Load packaged movies and return their corpus fingerprint, cached by file mtime+size."""
    movies = load_movies()
    st = DATA_PATH.stat()
    if FINGERPRINT_PATH.exists():
        try:
            cached = json.loads(FINGERPRINT_PATH.read_text(encoding="utf-8"))
            if cached.get("mtime_ns") == st.st_mtime_ns and cached.get("size") == st.st_size:
                return movies, cached["fingerprint"]
        except (OSError, ValueError, KeyError):
            pass
    fp = corpus_fingerprint(movies)
    try:
        CACHE_PATH.mkdir(parents=True, exist_ok=True)
        FINGERPRINT_PATH.write_text(
            json.dumps({"mtime_ns": st.st_mtime_ns, "size": st.st_size, "fingerprint": fp}),
            encoding="utf-8",
        )
    except OSError:
        pass
    return movies, fp


def load_stopwords() -> list[str]:
    return STOPWORDS_PATH.read_text(encoding="utf-8").splitlines()


def load_golden() -> list[dict]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["test_cases"]


def corpus_fingerprint(movies: list[dict]) -> str:
    """Changes whenever any movie changes, so caches built from older data get rebuilt."""
    blob = json.dumps(movies, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
