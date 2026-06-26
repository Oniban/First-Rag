# 🎬 RAG Movie Search Engine

A high-performance, dual-engine movie search platform implementing both **Keyword-based Retrieval** (Inverted Index, TF-IDF, and BM25) and **Dense Semantic Retrieval** (Sentence Transformers, Cosine Similarity, and Semantic Chunking).

---

## 📐 Architecture Overview

The application is structured into two main CLI-driven search engines:
1. **Keyword Search Engine (`keyword_search_cli.py`)**: Uses an inverted index, Porter Stemmer, and BM25 scoring for exact keyword matches.
2. **Semantic Search Engine (`semantic_search_cli.py`)**: Uses the `all-MiniLM-L6-v2` transformer model to embed movie descriptions and perform high-dimensional vector search.

```mermaid
graph TD
    Data[data/movies.json] --> KeywordCLI[cli/keyword_search_cli.py]
    Data --> SemanticCLI[cli/semantic_search_cli.py]

    subgraph Keyword Search Engine
        KeywordCLI --> Build[build] --> InvIndex[Inverted Index & TF/IDF]
        KeywordCLI --> Search[search / bm25search] --> Score[BM25 Scoring]
    end

    subgraph Semantic Search Engine
        SemanticCLI --> Embed[embed / embed_chunks] --> Model[SentenceTransformer: all-MiniLM-L6-v2]
        Model --> Cache[cache/movie_embeddings.npy]
        SemanticCLI --> SemSearch[search] --> CosSim[Cosine Similarity]
    end

    Score --> Results[Top Movie Recommendations]
    CosSim --> Results
```

---

## ⚙️ Local Setup & Environment Configuration

### Prerequisites
* **Python**: `>= 3.13` (The project specifies `requires-python = ">=3.13"` in `pyproject.toml` and `.python-version` is set to `3.13`).

---

### Method 1: Quick Setup with `uv` (Highly Recommended)

Since this project contains a `uv.lock` file, using **`uv`** (Astral's ultra-fast Python package installer) is the fastest and cleanest way to set up the project. It automatically manages the virtual environment and locks dependencies exactly.

1. **Install `uv`** (if not already installed):
   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   
   # Windows (PowerShell)
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **Sync and Create Virtual Environment**:
   Run the following command in the project root directory. This will automatically create a `.venv` directory and install all locked dependencies:
   ```bash
   uv sync
   ```

3. **Activate the Environment**:
   ```bash
   # macOS / Linux
   source .venv/bin/activate
   
   # Windows (Command Prompt)
   .venv\Scripts\activate
   
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   ```

---

### Method 2: Standard Setup with Python `venv` & `pip`

If you prefer to use the standard Python toolchain:

1. **Create the Virtual Environment (`.venv`)**:
   ```bash
   python3 -m venv .venv
   ```

2. **Activate the Environment**:
   * **macOS / Linux**:
     ```bash
     source .venv/bin/activate
     ```
   * **Windows**:
     ```cmd
     .venv\Scripts\activate
     ```

3. **Install the Required Packages**:
   Since the project uses a modern `pyproject.toml` configuration, you can install it in editable mode:
   ```bash
   pip install --upgrade pip
   pip install -e .
   ```

   > [!NOTE]
   > Alternatively, you can install the individual required packages manually if you prefer:
   > ```bash
   > pip install "nltk==3.9.1" "numpy==2.3.3" "sentence-transformers>=5.6.0"
   > ```

---

### ⚡ GPU Acceleration (NVIDIA CUDA Setup)

By default, the standard installation may install a CPU-only version of PyTorch, which is slower for dense semantic embedding and search. If you have an NVIDIA GPU, you can configure the environment to use **CUDA 12.4** for hardware acceleration.

#### Option A: Using `uv` (Recommended)
If you are using `uv` to manage your environment, do the following:

1. Open `pyproject.toml` and ensure `"torch==2.6.0"` is explicitly added to the `dependencies` list:
   ```toml
   dependencies = [
       "nltk==3.9.1",
       "numpy==2.3.3",
       "sentence-transformers>=5.6.0",
       "torch==2.6.0",
   ]
   ```
2. Save the file, then synchronize and reinstall PyTorch:
   ```bash
   uv sync --reinstall-package torch
   ```

#### Option B: Using Standard `pip`
If you are using the standard Python toolchain, activate your virtual environment and install the CUDA-enabled PyTorch directly:
```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

#### Verifying CUDA Support
Run the test script in the workspace to verify that PyTorch successfully detects your GPU:
```bash
python cli/lib/test.py
```
If configured correctly, it will output `True` followed by your NVIDIA GPU's name.

---

## 📦 Core Packages Installed

Here are the key dependencies configured in `pyproject.toml` that make this RAG engine function:

| Package | Version | Purpose |
| :--- | :--- | :--- |
| **`nltk`** | `3.9.1` | Provides natural language processing utilities, specifically the `PorterStemmer` for normalization. |
| **`numpy`** | `2.3.3` | Handles high-performance multi-dimensional array operations, vector operations, and cosine similarity calculations. |
| **`sentence-transformers`** | `>=5.6.0` | Powers the dense vector search using pre-trained transformer models (specifically `all-MiniLM-L6-v2`). |

---

## 🚀 How to Work Locally (CLI Usage)

Always run the commands from the **project root directory** with your `.venv` activated.

### 1. Keyword Search Engine (`keyword_search_cli.py`)

This engine implements classic information retrieval strategies including an Inverted Index, TF, IDF, TF-IDF, and the BM25 probabilistic relevance algorithm.

* **Step 1: Build the Inverted Index** (Must be done first to generate cached `.pkl` files):
  ```bash
  python cli/keyword_search_cli.py build
  ```

* **Step 2: Run a BM25 Search**:
  ```bash
  python cli/keyword_search_cli.py bm25search "Christopher Nolan action thriller"
  ```

* **Step 3: Run a Classic Inverted Index Search**:
  ```bash
  python cli/keyword_search_cli.py search "space exploration"
  ```

* **Inspect TF, IDF, and BM25 Scores**:
  ```bash
  # Find term frequency (TF) of a term in a specific doc ID
  python cli/keyword_search_cli.py tf 100 "space"

  # Find inverse document frequency (IDF) of a term
  python cli/keyword_search_cli.py idf "space"

  # Find TF-IDF score for a term in a doc
  python cli/keyword_search_cli.py tfidf 100 "space"

  # Find the BM25 TF score
  python cli/keyword_search_cli.py bm25tf 100 "space"
  ```

---

### 2. Semantic Search Engine (`semantic_search_cli.py`)

This engine implements dense vector retrieval. It encodes text descriptions into 384-dimensional dense vectors and compares them using cosine similarity.

* **Step 1: Verify Model Integrity**:
  Ensure the sentence transformer model downloads and loads correctly:
  ```bash
  python cli/semantic_search_cli.py verify
  ```

* **Step 2: Generate and Cache Embeddings**:
  Calculate and save embeddings for all movies to the `cache/` directory:
  ```bash
  python cli/semantic_search_cli.py verify_embeddings
  ```

* **Step 3: Run Semantic Search**:
  ```bash
  python cli/semantic_search_cli.py search "a mind-bending movie about dreams and heist"
  ```

* **Step 4: Test Text Chunking & Semantic Chunking**:
  You can test how the engine chunks text using standard sliding windows or semantic sentence boundaries:
  ```bash
  # Standard sliding window chunking
  python cli/semantic_search_cli.py chunk "Insert a long movie synopsis here to test chunking." --chunk-size 10 --overlap 2

  # Semantic sentence-based chunking
  python cli/semantic_search_cli.py semantic_chunk "Sentence one. Sentence two. Sentence three." --max-chunk-size 2
  ```

* **Step 5: Generate and Cache Chunk-Level Embeddings**:
  ```bash
  python cli/semantic_search_cli.py embed_chunks
  ```

---

## 📁 Directory Structure

```text
rag-search-engine/
├── cache/                  # Saved inverted indexes (.pkl) and vector embeddings (.npy)
├── cli/
│   ├── keyword_search_cli.py   # CLI interface for keyword/BM25 retrieval
│   ├── semantic_search_cli.py  # CLI interface for dense vector retrieval
│   └── lib/
│       ├── constants.py        # Configurable parameters (e.g. BM25 k1 & b)
│       ├── keyword_search.py   # TF, IDF, BM25, and index build logic
│       ├── search_utils.py     # Data-loading helpers and path resolutions
│       └── semantic_search.py  # SentenceTransformers embedding and similarity logic
├── data/
│   ├── movies.json         # Movie corpus dataset
│   └── stopwords.txt       # English stopwords for token filtering
├── pyproject.toml          # Project metadata and dependency definitions
├── uv.lock                 # Fast installation lockfile
└── README.md               # You are here!
```
