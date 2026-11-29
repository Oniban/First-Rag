# 🎬 RAG Movie Search Engine

A hybrid movie search engine with retrieval-augmented answers: **BM25** keyword search and **chunked dense retrieval** (MiniLM) fused with **Reciprocal Rank Fusion**, optional **cross-encoder / LLM reranking**, and **Gemini**-generated answers with citations.

---

## 📐 Architecture Overview

One long-lived `Engine` (`src/feelnima/engine.py`) loads the data, indexes and models once and runs the pipeline:

```mermaid
graph LR
    Q[Query] --> E[enhance<br/>spell / rewrite / expand]
    E --> BM25[BM25<br/>inverted index]
    E --> SEM[Semantic<br/>MiniLM chunk embeddings]
    BM25 --> F[Fuse<br/>RRF or weighted]
    SEM --> F
    F --> R[rerank<br/>cross-encoder / LLM]
    R --> A[answer<br/>Gemini, streamed]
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
Check that PyTorch detects your GPU:
```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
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

## 🚀 Usage

Everything runs through one command, `feelnima`, from anywhere inside the repo:

```bash
uv run feelnima build                                   # (re)build keyword index + chunk embeddings
uv run feelnima search "that bear movie where leo gets attacked"
uv run feelnima search "dreams heist" --mode bm25       # rrf (default) | weighted | bm25 | semantic
uv run feelnima search "scary bear" --rerank cross_encoder
uv run feelnima ask "funny movies about bears" --style citation   # rag | summarize | citation | question
```

Options shared by `search` and `ask`: `--limit`, `-k` (RRF constant), `--alpha` (BM25 weight in weighted mode),
`--enhance spell|rewrite|expand`, `--rerank cross_encoder|individual|batch`, `--judge` (LLM grades each result 0-3).

BM25, semantic and cross-encoder search work offline. `--enhance`, the LLM rerankers, `--judge` and `ask` need
`GEMINI_API_KEY` in your environment or a `.env` file.

The first run builds `cache/` automatically (about 73k chunk embeddings: quick on a GPU, several minutes on CPU).

---

## 📁 Directory Structure

```text
rag-search-engine/
├── src/feelnima/
│   ├── engine.py     # Engine + Result: retrieve, fuse (RRF / weighted), rerank, answer, judge
│   ├── keyword.py    # Tokenizer, inverted index, BM25
│   ├── semantic.py   # Sentence chunking, MiniLM embeddings, vectorized cosine search
│   ├── llm.py        # Lazy Gemini client, cached calls, streaming, all prompts
│   ├── paths.py      # Data / cache paths and loaders
│   └── cli.py        # `feelnima` command
├── tests/test_engine.py
├── data/             # movies.json, golden_dataset.json, stopwords.txt
├── cache/            # Generated indexes (gitignored)
└── pyproject.toml
```
