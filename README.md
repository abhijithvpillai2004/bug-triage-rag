# Bug Triage RAG

A multi-repo, codebase-aware bug triage engine that retrieves the most likely affected Python functions for a GitHub bug report, generates a structured root-cause hypothesis using **Groq** or **Gemini**, and **deterministically verifies every cited file, code quote, and line range** against the local source tree.

Evaluated quantitatively against **120 real closed GitHub bug issues** linked to their merged fix PRs across two repositories: **`pallets/flask`** (24 source files) and **`tox-dev/tox`** (132 source files).

<p align="center">
  <img src="docs/workbench.png" alt="Bug Triage RAG Workbench" width="80%" />
  <br />
  <em>Workbench — real <code>pallets/flask</code> issue (#5815) localized at <code>Hit@1</code> with 3/3 verbatim-verified code citations.</em>
</p>

## Highlights

- **AST-aware code chunking** (functions, methods, class headers with line numbers) vs. fixed-size sliding window baseline.
- **5 comparable retrieval strategies** running 100% locally on CPU: FAISS dense (`BAAI/bge-small-en-v1.5`), code-aware BM25 (`snake_case` + `camelCase`), Hybrid RRF, and Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`).
- **Provider-agnostic structured generation** (`groq` default with `openai/gpt-oss-120b`; optional `gemini`) with Pydantic JSON validation, 429 retry/backoff, and SHA-256 disk caching (`data/llm_cache.json`).
- **Deterministic citation & groundedness audit** verifying file existence, verbatim quote presence, and ±5 line-range accuracy directly against repository files on disk.
- **FastAPI backend + Streamlit workbench** supporting both `pallets/flask` and `tox-dev/tox` (14 unit & API tests passing).

## Architecture

```mermaid
flowchart LR
    A["GitHub Bug Report"] --> B["AST-Aware Chunker<br/>(functions, methods, classes)"]
    B --> C["Local Indexes<br/>FAISS (bge-small) + BM25"]
    C --> D["Top-K Code Snippets"]
    D --> E["LLM Triage Generator<br/>Groq / Gemini + Disk Cache"]
    E --> F["Pydantic JSON Report"]
    F --> G["Deterministic Citation Auditor<br/>(file, quote & ±5 line check)"]
    G --> H["FastAPI (/triage) & Streamlit UI"]
```

## Retrieval Evaluation

60 closed bug issues per repository, each paired with its real merged fix PR (1–3 modified `.py` source files, excluding tests and docs). Zero LLM calls required.

<p align="center">
  <img src="docs/benchmarks.png" alt="Retrieval Ablation and Citation Audit Benchmarks" width="80%" />
  <br />
  <em>Benchmarks tab — side-by-side retrieval ablation (60 issues) and Zero-shot vs. AST-RAG citation audit.</em>
</p>

### `pallets/flask` (24 source `.py` files · 359 fixed / 408 AST chunks)

| Strategy | File `Hit@1` | File `Hit@5` | File `Recall@5` | File `MRR` | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Fixed-size + Dense (FAISS) | 56.7% | **90.0%** | **80.0%** | 0.698 | 2.5 |
| AST + Dense (FAISS) | **63.3%** | 88.3% | 77.8% | **0.727** | **1.4** |
| AST + Sparse (BM25) | 60.0% | 80.0% | 69.2% | 0.687 | 11.1 |
| AST + Hybrid (BM25 + FAISS + RRF) | **63.3%** | 85.0% | 76.7% | 0.722 | 10.7 |
| AST + Hybrid + Cross-Encoder Rerank | 51.7% | 83.3% | 72.2% | 0.647 | 3645.2 |

### `tox-dev/tox` (132 source `.py` files · 1,154 fixed / 1,684 AST chunks)

| Strategy | File `Hit@1` | File `Hit@5` | File `Recall@5` | File `MRR` | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Fixed-size + Dense (FAISS) | 53.3% | 90.0% | 80.6% | 0.700 | **4.3** |
| AST + Dense (FAISS) | 56.7% | 90.0% | 80.3% | 0.716 | 6.2 |
| AST + Sparse (BM25) | 56.7% | 81.7% | 72.5% | 0.677 | 200.6 |
| **AST + Hybrid (BM25 + FAISS + RRF)** | **61.7%** | **90.0%** | **81.9%** | **0.730** | 253.9 |
| AST + Hybrid + Cross-Encoder Rerank | 53.3% | 90.0% | 80.8% | 0.677 | 2701.4 |

**Key findings:**
- **AST > fixed-size on both repos:** `+6.6 pts Hit@1` on `flask` (`MRR 0.698 → 0.727`), `+3.4 pts Hit@1` on `tox` (`MRR 0.700 → 0.716`).
- **Hybrid RRF wins on the larger codebase:** On 132-file `tox`, fusing BM25 + FAISS via RRF outperformed every other strategy (`+8.4 pts Hit@1` over fixed-size dense, `81.9% Recall@5`, `0.730 MRR`).
- **Domain mismatch hurts reranking:** The general-purpose MS MARCO cross-encoder (`ms-marco-MiniLM-L-6-v2`) degraded `Hit@1` on *both* `flask` (`-11.6 pts`) and `tox` (`-8.4 pts`) while adding 2.7–3.6s CPU latency.

## End-to-End Triage & Citation Groundedness

Evaluated using Groq `openai/gpt-oss-120b` with 95% Wilson score confidence intervals on `Hit@1`.

### `pallets/flask` (`n = 45`)

| Pipeline | `n` | `Hit@1` (95% CI) | `Hit@3` | `Recall@3` | Real File % | Verified Quote % | Line-Match % (±5) | Avg Tokens | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot LLM (No RAG) | 45 | **77.8%** [63.7–87.5] | **86.7%** | **76.3%** | 91.5% | 0.0% | 0.0% | 1,202 | 3,469 |
| **AST-RAG (`ast_dense`, top-5)** | 45 | 75.6% [61.3–85.8] | 77.8% | 64.4% | **100.0%** | **92.2%** | **74.8%** | 3,246 | 14,280 |

### `tox-dev/tox` (`n = 30`)

| Pipeline | `n` | `Hit@1` (95% CI) | `Hit@3` | `Recall@3` | Real File % | Verified Quote % | Line-Match % (±5) | Avg Tokens | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot LLM (No RAG) | 30 | **83.3%** [66.4–92.7] | **90.0%** | **76.7%** | 86.7% | 0.0% | 0.0% | 1,678 | 6,234 |
| **AST-RAG (`ast_hybrid`, top-5)** | 30 | 80.0% [62.7–90.5] | 83.3% | 70.0% | **100.0%** | **95.0%** | **74.4%** | 3,757 | 17,132 |

**Key findings & data audit:**
- **Sample-size lesson:** An initial `n = 15` Flask run showed AST-RAG ahead on `Hit@1` (`86.7%` vs `73.3%`), but expanding to **`n = 45`** yielded overlapping 95% CIs (`[61.3–85.8]` vs `[63.7–87.5]`) — small, famous repos like Flask are well-memorized by frontier LLMs.
- **Filename-leakage audit:** Checking whether ground-truth filenames appear inside `issue_title + issue_body` showed **14/60 (`23.3%`)** on `flask` vs. **53/60 (`88.3%`)** on `tox` (mostly stack traces), explaining Zero-shot's high file-level hit rate on `tox` without reading code.
- **Groundedness advantage:** Across both repos, Zero-shot hallucinated non-existent paths (`8.5%` on `flask`, `13.3%` on `tox`) and produced **0%** verifiable citations. AST-RAG reached **100.0%** real repository files, **92.2–95.0%** verbatim-verified quotes, and **74.4–74.8%** line matches within ±5 lines.
- **Cost/latency trade-off:** Grounding increases total tokens ~2.2–2.7×. Reported latencies include free-tier Groq TPM pacing on consecutive reasoning calls; cached responses return instantly.

## Failure-Case Analysis & Limitations

1. **Snapshot / refactor drift (`flask #3193`, `#4948`, `#4993`):** Repositories are indexed at `HEAD` rather than each PR's `base_sha`. Older issues miss when logic moved (e.g., into `src/flask/sansio/`) or symbols were deleted (`#4993` removed `locked_cached_property`).
2. **Sparse module-level files (`flask #5691`, `#5230`, `#4791`):** Tiny re-export files like `src/flask/__init__.py` lack rich function docstrings, reducing dense semantic recall.
3. **Minor quote drift (`flask #6093`, `#5916`, `#5895`):** On all three, the model hit `Hit@1 = 1` but failed strict verbatim matching on one citation due to small whitespace edits (e.g., `lstrip('/') }`) or quoting a proposed fix signature instead of the current line.
4. **No explanation-level rubric yet:** Evaluation measures file localization and citation faithfulness, not semantic correctness of the prose root-cause hypothesis against each PR diff.

## Project Structure

```text
bug-triage-rag/
├── app/
│   └── streamlit_app.py        # 3-tab interactive workbench & benchmark charts
├── src/
│   ├── config.py               # Paths, multi-repo resolver, local cache dirs
│   ├── collect_eval_data.py    # GitHub issue -> fix PR collector (uses gh CLI in memory)
│   ├── chunking.py             # Fixed-size baseline & AST-aware Python chunker
│   ├── indexing.py             # FAISS + code-aware BM25 index builder
│   ├── retrieval.py            # Dense, BM25, Hybrid RRF, and Cross-Encoder retrieval
│   ├── triage.py               # Groq/Gemini JSON generator with Pydantic + disk cache
│   ├── eval_retrieval.py       # 5-strategy retrieval benchmark (Hit@K, Recall@5, MRR)
│   ├── eval_triage.py          # Zero-shot vs. RAG + deterministic citation auditor
│   └── api.py                  # FastAPI service (/health, /issues, /eval-summary, /triage)
├── tests/
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   ├── test_triage.py
│   └── test_api.py
├── .env.example
├── pytest.ini
└── requirements.txt
```

## Quick Start

```powershell
# 1. Install dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure API key (Groq default; Gemini optional)
copy .env.example .env
# Add GROQ_API_KEY=... (or GEMINI_API_KEY=...) to .env

# 3. Clone target repo(s)
git clone --depth 1 https://github.com/pallets/flask.git data/repos/flask
git clone --depth 1 https://github.com/tox-dev/tox.git data/repos/tox

# 4. Collect real issue -> PR eval pairs, chunk, and build local indexes
python -m src.collect_eval_data --repo pallets/flask --target-count 60
python -m src.chunking --repo pallets/flask
python -m src.indexing --repo pallets/flask

# Repeat for tox-dev/tox
python -m src.collect_eval_data --repo tox-dev/tox --target-count 60
python -m src.chunking --repo tox-dev/tox
python -m src.indexing --repo tox-dev/tox

# 5. Run evaluations
python -m src.eval_retrieval --repo pallets/flask
python -m src.eval_retrieval --repo tox-dev/tox
python -m src.eval_triage --repo pallets/flask --limit 45 --sleep 4.0
python -m src.eval_triage --repo tox-dev/tox --limit 30 --mode ast_hybrid --sleep 4.5

# 6. Run tests
pytest

# 7. Start FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn src.api:app --reload --port 8000

# 8. Launch Streamlit workbench (works standalone or via FastAPI)
streamlit run app/streamlit_app.py
```

### Index Any Python Repository (Local or GitHub)

To triage bugs against your own codebase (no GitHub PR collection or manual copying required):

```powershell
# Local folder already on disk
python -m src.chunking --repo my-app --repo-dir /path/to/my-app --subdir src
python -m src.indexing --repo my-app

# Or any public GitHub repo (shallow clone)
git clone --depth 1 https://github.com/OWNER/REPO.git data/repos/REPO
python -m src.chunking --repo OWNER/REPO --subdir src
python -m src.indexing --repo OWNER/REPO
```

*(Change `--subdir .` if your `.py` files sit at the repo root instead of `src/`.)*

Refresh the Streamlit app (or query `/health` on FastAPI) and the repo will automatically appear in the repository selector. All generated chunks, indexes, and any local path pointer (`repo_meta.json`) stay under `data/projects/<name>/` (gitignored). Citation verification reads directly from the source folder on disk; `Hit@1` / `Hit@3` scoring is shown only when a ground-truth `eval_issues.json` exists.

*Note:* Hugging Face, Sentence-Transformers, and PyTorch caches default to `data/cache/` inside the repository directory (ignored by git).
