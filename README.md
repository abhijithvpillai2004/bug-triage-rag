# Codebase-Aware Bug & PR Triage Engine (RAG)

A free, locally runnable GenAI project that takes a real GitHub bug report, retrieves the most likely affected functions/files from a Python codebase using **AST-aware chunking + hybrid search (BM25 + FAISS) + cross-encoder reranking**, and asks an LLM (Gemini or Groq free tier) to produce a **cited root-cause hypothesis**.

Evaluated quantitatively against **real closed GitHub issues and their linked fix PRs**.

## 10-Day Roadmap
- [x] **Day 1:** Project setup, GitHub eval dataset collector (`src/collect_eval_data.py`)
- [x] **Day 2:** Fixed-size vs. AST-aware code chunkers (`src/chunking.py`) + unit tests
- [x] **Day 3:** Local indexing with `BAAI/bge-small-en-v1.5`, `FAISS`, and `BM25` (`src/indexing.py`)
- [x] **Day 4:** Hybrid retrieval (Reciprocal Rank Fusion) + Cross-Encoder reranking (`src/retrieval.py`)
- [x] **Day 5:** LLM triage generator (Groq `openai/gpt-oss-120b` default + optional Gemini) with strict JSON schema + disk cache (`src/triage.py`)
- [x] **Day 6:** Automated retrieval evaluation (`Recall@5`, `Hit@1`, `Hit@5`, `MRR`) (`src/eval_retrieval.py`)
- [x] **Day 7:** Programmatic code-citation & groundedness audit (`src/eval_triage.py`)
- [x] **Day 8:** FastAPI backend (`/triage`, `/issues`, `/eval-summary`, `/health`) (`src/api.py`)
- [x] **Day 9:** Streamlit demo UI (`app/streamlit_app.py`)
- [x] **Day 10:** Final results table, architecture diagram, and failure-case analysis *(optional: add screenshots/GIF in `docs/`)*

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

## Quick Start (Days 1–9)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install Day 1-2 dependencies
pip install -r requirements.txt

# 3. Copy environment template (optional: add free GITHUB_TOKEN for faster data collection)
copy .env.example .env

# 4. Clone the target repo (default: pallets/flask — small, clean Python codebase)
git clone --depth 1 https://github.com/pallets/flask.git data/repos/flask

# 5. Collect real bug issue -> fix PR ground truth pairs
python -m src.collect_eval_data --repo pallets/flask --target-count 60

# 6. Run both chunkers (fixed-size baseline vs. AST-aware)
python -m src.chunking --repo-dir data/repos/flask --subdir src

# 7. Run unit tests
pytest

# 8. Start the FastAPI backend (interactive docs at http://127.0.0.1:8000/docs)
uvicorn src.api:app --reload --port 8000

# 9. Launch the Streamlit demo workbench (works standalone OR via FastAPI)
streamlit run app/streamlit_app.py
```

## Retrieval Evaluation Results (60 Real Bug Issues per Repo)

### Repo 1 — `pallets/flask` (24 source `.py` files · 359 fixed / 408 AST chunks)

| Strategy | File `Hit@1` | File `Hit@5` | File `Recall@5` | File `MRR` | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Fixed-size + Dense (FAISS) | 56.7% | **90.0%** | **80.0%** | 0.698 | 2.5 |
| AST + Dense (FAISS) | **63.3%** | 88.3% | 77.8% | **0.727** | **1.4** |
| AST + Sparse (BM25) | 60.0% | 80.0% | 69.2% | 0.687 | 11.1 |
| AST + Hybrid (BM25 + FAISS + RRF) | **63.3%** | 85.0% | 76.7% | 0.722 | 10.7 |
| AST + Hybrid + Cross-Encoder Rerank | 51.7% | 83.3% | 72.2% | 0.647 | 3645.2 |

### Repo 2 — `tox-dev/tox` (132 source `.py` files · 1,154 fixed / 1,684 AST chunks — 5.5× larger)

| Strategy | File `Hit@1` | File `Hit@5` | File `Recall@5` | File `MRR` | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Fixed-size + Dense (FAISS) | 53.3% | 90.0% | 80.6% | 0.700 | **4.3** |
| AST + Dense (FAISS) | 56.7% | 90.0% | 80.3% | 0.716 | 6.2 |
| AST + Sparse (BM25) | 56.7% | 81.7% | 72.5% | 0.677 | 200.6 |
| **AST + Hybrid (BM25 + FAISS + RRF)** | **61.7%** | **90.0%** | **81.9%** | **0.730** | 253.9 |
| AST + Hybrid + Cross-Encoder Rerank | 53.3% | 90.0% | 80.8% | 0.677 | 2701.4 |

*Cross-repo retrieval findings:*
- **AST > Fixed-size on both repos:** `+6.6 pts Hit@1` on `flask` (`0.698 → 0.727 MRR`), `+3.4 pts Hit@1` on `tox` (`0.700 → 0.716 MRR`).
- **Hybrid RRF clearly wins on the larger codebase:** On 132-file `tox`, combining BM25 + FAISS via RRF beat *every* other strategy (`+8.4 pts Hit@1` over Fixed+Dense, `+5.0 pts` over AST+Dense, `0.730 MRR`).
- **Negative finding replicated across both repos:** The generic web-search cross-encoder (`ms-marco-MiniLM-L-6-v2`) degraded `Hit@1` on *both* `flask` (`-11.6 pts`) and `tox` (`-8.4 pts`) while adding 2.7–3.6s CPU latency — confirming domain mismatch matters.

## End-to-End GenAI & Citation Groundedness Results (Groq `openai/gpt-oss-120b`)

### `pallets/flask` (`n = 45`, 95% Wilson CI)

| Pipeline | `n` | `Hit@1` (95% CI) | `Hit@3` | `Recall@3` | Real File % | Verified Quote % | Line-Match % (±5) | Avg Tokens | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot LLM (No RAG) | 45 | **77.8%** [63.7–87.5] | **86.7%** | **76.3%** | 91.5% | 0.0% | 0.0% | 1,202 | 3,469 |
| **AST-RAG (`ast_dense`, top-5)** | 45 | 75.6% [61.3–85.8] | 77.8% | 64.4% | **100.0%** | **92.2%** | **74.8%** | 3,246 | 14,280 |

### `tox-dev/tox` (AST-Hybrid-RAG — *10/30 RAG cached so far; 20 remaining after Groq 100 RPD reset*)

| Pipeline | `n` | `Hit@1` (95% CI) | `Hit@3` | `Recall@3` | Real File % | Verified Quote % | Line-Match % (±5) | Avg Tokens | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot LLM (No RAG) | 30 | 83.3% [66.4–92.7] | 90.0% | 76.7% | 86.7% | 0.0% | 0.0% | 1,678 | 6,234 |
| AST-RAG (`ast_hybrid`, top-5) | 10 | 80.0% [49.0–94.3] | 80.0% | 66.7% | **100.0%** | **90.0%** | **83.3%** | 3,650 | 17,843 |

*Critical scientific & data-audit findings:*
- **Why sample size matters:** At `n = 15` on `flask`, AST-RAG appeared to beat Zero-shot (`86.7%` vs `73.3%`). Expanding to **`n = 45`** showed overlapping 95% CIs (`[63.7–87.5]` vs `[61.3–85.8]`) — proving `n = 15` was small-sample noise on a small memorized repo.
- **Filename-leakage audit in real GitHub issues:** Checking whether the ground-truth filename appeared directly in `issue_title + issue_body` revealed **14/60 (`23.3%`)** on `pallets/flask` vs. **53/60 (`88.3%`)** on `tox-dev/tox`! Many recent `tox` issues paste exact tracebacks/paths right in the report, letting Zero-shot copy the filename without reading code — yet Zero-shot *still* hallucinated **13.3%** non-existent file paths (`86.7% Real File %`) vs. **8.5%** on Flask, and produced **0%** verifiable code citations.
- **Where RAG wins unambiguously on both repos:** **100.0% real repo files** (zero hallucinated paths), **90.0–92.2% verbatim-verified code quotes**, and **74.8–83.3% exact ±5 line matches** — versus **0%** for Zero-shot.
- **Trade-off:** Grounding adds ~2.2–2.7× total tokens and higher latency (Groq free-tier TPM throttling contributed to multi-second waits on consecutive reasoning calls). All responses are cached in `data/llm_cache.json`.

## Failure-Case Analysis & Limitations

Inspecting the actual misses across our 60-issue retrieval eval and 15-issue triage eval surfaced three realistic failure modes:

1. **Snapshot / refactor drift (`#3193`, `#4948`, `#4993`):** Because we indexed Flask at `HEAD` rather than each PR's exact `base_sha`, older fixes fail when code was moved into `src/flask/sansio/` or deleted (e.g., `#4993` literally removed `locked_cached_property`). *Next step:* check out each PR's parent commit or index per release tag.
2. **Sparse module-level files (`#5691`, `#5230`, `#4791`):** Issues touching tiny re-export files like `src/flask/__init__.py` (or docs links inside `__init__.py`) lack rich function docstrings, making dense semantic matching harder. *Next step:* add import-graph / file-path metadata boosts.
3. **Minor quote drift caught by our strict verifier (`#6093`, `#5916`, `#5895`):** On all three issues the LLM still hit **`Hit@1 = 1`**, but failed exact verbatim matching on one citation due to tiny whitespace/formatting edits (e.g., `lstrip('/') }`) or quoting a proposed fix signature instead of the current line. *Next step:* add AST-line snapping / fuzzy-diff feedback before returning citations.

## Demo Screenshots (Optional)

Drop 2–3 screenshots or a short GIF from the Streamlit app into `docs/` (e.g., `docs/workbench.png`, `docs/benchmarks.png`) and embed them here.

## Resume Bullet Ideas (Verified Numbers)

- Built a multi-repo codebase-aware bug triage RAG engine (FastAPI, Streamlit, FAISS, BM25, Groq `openai/gpt-oss-120b`) benchmarked across **120 real GitHub bug issues** (`pallets/flask`, 24 files; `tox-dev/tox`, 132 files); AST-aware chunking beat fixed-size chunking on both repos, Hybrid RRF achieved **`61.7% Hit@1` / `0.730 MRR`** on `tox` (`+8.4 pts` over dense baseline), and a generic MS MARCO cross-encoder degraded `Hit@1` on both (`-8.4` to `-11.6 pts`).
- Added strict Pydantic JSON generation, 95% Wilson CI reporting, and deterministic code-citation auditing; on **`n = 45` `flask` issues**, AST-RAG eliminated hallucinated file paths (**`91.5% → 100.0%`**) and reached **`92.2%` verbatim-verified quotes** (**`74.8%`** within ±5 lines) vs. **`0%`** zero-shot, while a data-leakage audit exposed filename presence in **`88.3%`** of `tox` issue texts (`23.3%` in `flask`).
