# Feelnima

A hybrid movie search engine with retrieval-augmented answers: **BM25** keyword search and **chunked dense retrieval** (bge-small) fused into one hybrid ranking, optional **cross-encoder / LLM reranking**, and streamed **Gemini** answers with citations, all in a terminal UI.

> **What came next:** [FeelNima](https://github.com/Oniban/_Feelnima), a web app that recommends movies by mood, built on what this project taught me.

![Feelnima TUI: search view](docs/tui-search.svg)

---

## Architecture Overview

One long-lived `Engine` (`src/feelnima/engine.py`) loads the data, indexes and models once and runs the pipeline:

```mermaid
graph LR
    Q[Query] --> E[enhance<br/>spell / rewrite / expand]
    E --> BM25[BM25<br/>inverted index]
    E --> SEM[Semantic<br/>bge-small chunk embeddings]
    BM25 --> F[Fuse<br/>RRF or weighted]
    SEM --> F
    F --> R[rerank<br/>cross-encoder blend / LLM]
    R --> A[answer<br/>Gemini, streamed]
```

---

## Local Setup & Environment Configuration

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
   > pip ignores the uv-specific PyTorch source, so on **Windows** it installs a CPU-only build. For NVIDIA GPU
   > support, install PyTorch first, then the project:
   > ```bash
   > pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
   > pip install -e .
   > ```

---

### Platforms and GPU support

| Platform | PyTorch build `uv sync` installs | Device used |
|---|---|---|
| Linux x86_64 | CUDA 12.4 | NVIDIA GPU if present, otherwise CPU |
| Windows x64 | CUDA 12.4 | NVIDIA GPU if present, otherwise CPU |
| macOS on Apple Silicon | PyPI build | Apple GPU (MPS) |

Intel Macs and ARM Linux aren't supported: PyTorch 2.6 publishes no Python 3.13 wheels for them.
The device is picked automatically at startup (`src/feelnima/semantic.py: pick_device`) and shown in the TUI's top bar.

Check what PyTorch sees:
```bash
uv run python -c "import torch; print('cuda', torch.cuda.is_available(), '| mps', torch.backends.mps.is_available())"
```

For the TUI on Windows, use Windows Terminal; the legacy console host renders colours and box drawing poorly.

---

## Core Packages Installed

Here are the key dependencies configured in `pyproject.toml` that make this RAG engine function:

| Package | Version | Purpose |
| :--- | :--- | :--- |
| **`nltk`** | `3.9.1` | Provides natural language processing utilities, specifically the `PorterStemmer` for normalization. |
| **`numpy`** | `2.3.3` | Handles high-performance multi-dimensional array operations, vector operations, and cosine similarity calculations. |
| **`textual`** | `>=8.2` | The terminal UI. |
| **`sentence-transformers`** | `>=5.6.0` | Powers the dense vector search using pre-trained transformer models (`BAAI/bge-small-en-v1.5` embeddings, `ms-marco-TinyBERT-L2-v2` cross-encoder). |

---

## Usage

### Terminal UI

```bash
uv run feelnima
```

Indexes and models load in the background behind a splash screen. Type a description, even a vague one, and press
Enter. Results show *why* each movie ranked: a score bar plus its rank in BM25 (violet) and semantic search (teal).
The details pane highlights your query terms in the plot.

| Key | Action |
|---|---|
| `/` · `Esc` | Focus the search box · the results (shortcuts work from the results) |
| `m` | Cycle retrieval: hybrid weighted → hybrid RRF → BM25 → semantic |
| `e` | Cycle LLM query rewrite: off → spelling → rewrite → expand |
| `r` | Cycle reranker: off → cross-encoder → LLM per movie → LLM batch |
| `a` | Cycle answer style: off → recommend → summary → with citations → Q&A (streams in) |
| `c` | Compare view: BM25, semantic and hybrid side by side |
| `1`–`9` · `y` | Jump to result *n* (handy for `[n]` citations) · copy the selected title |

The status bar shows timings for each stage (rewrite, retrieve, rerank, answer).

![Compare view](docs/tui-compare.svg)

### CLI

Everything is also available as plain commands:

```bash
uv run feelnima build                                   # (re)build keyword index + chunk embeddings
uv run feelnima search "a theme park where cloned dinosaurs escape"
uv run feelnima search "dreams heist" --mode bm25       # weighted (default) | rrf | bm25 | semantic
uv run feelnima search "scary bear" --rerank cross_encoder
uv run feelnima ask "funny movies about bears" --style citation   # rag | summarize | citation | question
```

Options shared by `search` and `ask`: `--limit`, `-k` (RRF constant), `--alpha` (BM25 weight in weighted mode, default 0.2),
`--enhance spell|rewrite|expand`, `--rerank cross_encoder|individual|batch`, `--judge` (LLM grades each result 0-3).

BM25, semantic and cross-encoder search work offline. `--enhance`, the LLM rerankers, `--judge` and `ask` need
`GEMINI_API_KEY` in your environment or a `.env` file.

The first run builds the indexes (about 73k chunk embeddings: quick on a GPU, roughly 45 minutes on CPU) in your
user cache folder: `~/.cache/feelnima` on Linux, `~/Library/Caches/feelnima` on macOS,
`%LOCALAPPDATA%\feelnima\Cache` on Windows. They're fingerprinted against the movie data and rebuild
automatically when it changes.

### Install as a command

The data ships inside the package, so `feelnima` works from any directory:

```bash
uv tool install git+https://github.com/Oniban/First-Rag
feelnima
```

---

## Retrieval Evaluation

```bash
uv run feelnima eval                    # TREC/MS tip-of-the-tongue benchmark, k=10
uv run feelnima eval --dataset golden -k 5
```

**Tip-of-the-tongue benchmark (`src/feelnima/data/tot_benchmark.json`, 138 queries).** These are real questions people posted
while trying to recall a movie ("saw it on VHS in the 90s, a boy and a man hiding in a shed from flying metal balls…"),
each with exactly one correct answer. They come from the
[TREC 2023 Tip-of-the-Tongue track](https://trec-tot.github.io/guidelines-2023) (train + dev) and
[MS-ToT](https://github.com/microsoft/Tip-of-the-Tongue-Known-Item-Retrieval-Dataset-for-Movie-Identification)
(Arguello et al., CHIIR 2021, CC BY-SA 4.0). Only questions whose answer exists in `movies.json` are kept,
matched by Wikipedia title, and titles shared by two movies are dropped.

### Tuning: what moved the numbers

Settings were picked on the **90 MS-ToT questions** and checked on the **48 held-out TREC questions**, so the
gains aren't just fitted to the test set.

| Change (all 138 questions) | R@10 | MRR | nDCG@10 |
|---|---:|---:|---:|
| Starting default: RRF, MiniLM embeddings | 0.268 | 0.136 | 0.167 |
| Best starting method: weighted α=0.5, MiniLM | 0.283 | 0.150 | 0.181 |
| + `bge-small-en-v1.5` with query instruction, α=0.2 | 0.283 | 0.179 | 0.203 |
| **+ cross-encoder blended at 30%** (current default for `--rerank cross_encoder`) | **0.290** | **0.190** | **0.214** |

| Experiment | Tuning split (nDCG@10) | Held-out split (nDCG@10) | Kept? |
|---|---:|---:|---|
| Semantic alone: MiniLM → bge-small + instruction | 0.086 → 0.125 | 0.066 → 0.165 | Yes, biggest win |
| Weighted fusion α: 0.5 → 0.2 | 0.179 → 0.189 | 0.185 → 0.202 | Yes |
| Cross-encoder: replace score → blend 30% | 0.130 → 0.199 | 0.156 → 0.241 | Yes, reranking went from hurting to helping |
| BM25 k1/b grid, RRF k sweep, splitting queries into sentences | ± noise | ± noise | No, left at defaults |

Overall, on the data the tuning ran on: **+28% nDCG@10 and +40% MRR** over the starting default. The right
movie isn't found much more often, but it lands much nearer the top.

### Current results (GPU)

Output of `uv run feelnima eval` with the shipped defaults (bge-small, α=0.2, 30% cross-encoder blend) on an
NVIDIA RTX 3050 6GB Laptop GPU. Latencies are per query and include query embedding and reranking.

These were measured after cleaning `movies.json`, which had about 9,600 literal `\uXXXX` escapes (`é`, curly
quotes, dashes) that the indexes had been built from. With the clean text, the cross-encoder blend's edge over
plain weighted fusion shrank (nDCG@10 0.214 → 0.206), and its recall is now slightly below fusion alone.
Against the starting default the shipped system is still **+23% nDCG@10 and +38% MRR**.

| Method (tip-of-the-tongue, k=10) | P@10 | R@10 | MRR | nDCG@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.024 | 0.239 | 0.118 | 0.146 | 292 | 699 |
| Semantic (bge-small, chunked) | 0.022 | 0.217 | 0.111 | 0.136 | 51 | 69 |
| RRF (k=60) | 0.026 | 0.261 | 0.166 | 0.189 | 373 | 804 |
| Weighted hybrid (α=0.2) | **0.028** | **0.275** | 0.179 | 0.202 | 370 | 782 |
| Weighted + cross-encoder blend | 0.027 | 0.268 | **0.187** | **0.206** | 641 | 1309 |

| Method (golden, 10 short queries, k=5) | P@5 | R@5 | MRR | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.420 | 0.541 | 0.783 | 0.667 | 5 | 11 |
| Semantic (bge-small, chunked) | 0.280 | 0.396 | 0.700 | 0.481 | 50 | 61 |
| RRF (k=60) | 0.380 | 0.503 | 0.833 | 0.626 | 61 | 69 |
| Weighted hybrid (α=0.2) | **0.420** | **0.522** | **0.900** | **0.677** | 58 | 64 |
| Weighted + cross-encoder blend | 0.380 | 0.497 | 0.883 | 0.642 | 128 | 140 |

Semantic search on the GPU takes about 50 ms per query. BM25 runs on the CPU, so on the long tip-of-the-tongue
questions it's the slower retriever. The cross-encoder blend adds about 270 ms at p50, now for a small gain, so
it stays opt-in (`r` in the TUI, `--rerank cross_encoder` in the CLI).

<details>
<summary>Baseline tables before tuning (MiniLM embeddings, CPU latencies)</summary>

| Method (tip-of-the-tongue, k=10) | P@10 | R@10 | MRR | nDCG@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.024 | 0.239 | 0.119 | 0.147 | 144 | 319 |
| Semantic (MiniLM, chunked) | 0.012 | 0.123 | 0.066 | 0.079 | 171 | 241 |
| Weighted hybrid (α=0.5) | 0.028 | 0.283 | 0.150 | 0.181 | 202 | 364 |
| RRF (k=60) | 0.027 | 0.268 | 0.136 | 0.167 | 215 | 400 |
| RRF + cross-encoder (score replaced) | 0.019 | 0.188 | 0.105 | 0.125 | 648 | 1034 |

| Method (golden, 10 short queries, k=5) | P@5 | R@5 | MRR | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.420 | 0.546 | 0.783 | 0.667 | 4 | 9 |
| Semantic | 0.320 | 0.464 | 0.758 | 0.551 | 153 | 481 |
| Weighted hybrid (α=0.5) | 0.420 | 0.532 | 0.883 | 0.681 | 146 | 181 |
| RRF (k=60) | 0.440 | 0.572 | 0.808 | 0.678 | 145 | 191 |
| RRF + cross-encoder (score replaced) | 0.360 | 0.486 | 0.950 | 0.649 | 306 | 350 |

</details>

**Notes**
- On tip-of-the-tongue questions, random guessing finds the movie in the top 10 only 0.2% of the time
  (10 out of 5,000 movies).
- The tuning rows were measured with offline sweep scripts that use the same retrieval logic, on CPU. The
  shipped code reproduces them (see *Current results (GPU)*; weighted α=0.2 differs only by rounding, 0.204 vs 0.203).
- Latencies vary by machine and across runs. Regenerate both tables with `uv run feelnima eval` and
  `uv run feelnima eval --dataset golden -k 5`.
- The cross-encoder (`ms-marco-TinyBERT-L2-v2`) was trained on short web search queries. Used on its own it
  misranks these long, rambling questions, but as a 30% blend it adds a useful signal.

---

## Directory Structure

```text
rag-search-engine/
├── src/feelnima/
│   ├── engine.py     # Engine + Result: retrieve, fuse (RRF / weighted), rerank, answer, judge
│   ├── keyword.py    # Tokenizer, inverted index, BM25
│   ├── semantic.py   # Sentence chunking, bge-small embeddings, vectorized cosine search
│   ├── evaluate.py   # P@k, Recall@k, MRR, nDCG@k + latency per method
│   ├── tui.py        # Textual app (tui.tcss = its stylesheet)
│   ├── llm.py        # Lazy Gemini client, cached calls, streaming, all prompts
│   ├── paths.py      # Data / cache paths, loaders, corpus fingerprint
│   ├── cli.py        # `feelnima` command
│   └── data/         # movies.json, tot_benchmark.json, golden_dataset.json, stopwords.txt
├── tests/
│   ├── test_unit.py         # fast, model-free: BM25, fusion maths, rerank parsing, metrics, data
│   └── test_integration.py  # real engine + headless TUI; skipped until the indexes are built
├── docs/             # TUI screenshots
├── .github/workflows/ci.yml  # unit tests on Linux, Windows and macOS
└── pyproject.toml
```

## Tests

```bash
uv run pytest
```

The unit tests use a four-movie corpus with fake models, so they run in seconds on any machine; CI runs them on
Linux, Windows and macOS. The integration tests load the real engine and drive the TUI headlessly. They run
automatically once the indexes exist and are skipped before that.

## License

Code: MIT (see [LICENSE](LICENSE)). The tip-of-the-tongue benchmark is derived from
[MS-ToT](https://github.com/microsoft/Tip-of-the-Tongue-Known-Item-Retrieval-Dataset-for-Movie-Identification)
(CC BY-SA 4.0) and the [TREC 2023 ToT track](https://trec-tot.github.io/guidelines-2023) data.
