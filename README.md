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
- [ ] **Day 8:** FastAPI backend (`/triage`, `/eval-summary`, `/health`)
- [ ] **Day 9:** Streamlit demo UI
- [ ] **Day 10:** Final results table, failure analysis, and demo GIF

## Quick Start (Day 1 & Day 2)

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
```

## Retrieval Evaluation Results (60 Real `pallets/flask` Bug Issues)

| Strategy | File `Hit@1` | File `Hit@5` | File `Recall@5` | File `MRR` | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Fixed-size + Dense (FAISS) | 56.7% | **90.0%** | **80.0%** | 0.698 | 2.5 |
| AST + Dense (FAISS) | **63.3%** | 88.3% | 77.8% | **0.727** | **1.4** |
| AST + Sparse (BM25) | 60.0% | 80.0% | 69.2% | 0.687 | 11.1 |
| AST + Hybrid (BM25 + FAISS + RRF) | **63.3%** | 85.0% | 76.7% | 0.722 | 10.7 |
| AST + Hybrid + Cross-Encoder Rerank | 51.7% | 83.3% | 72.2% | 0.647 | 3645.2 |

*Key finding:* AST-aware chunking improved top-1 file localization (**+6.6 pts `Hit@1`**, **0.698 → 0.727 `MRR`**) at **1.4 ms**, while a general-purpose web-search reranker (`ms-marco-MiniLM-L-6-v2`) degraded code retrieval (**-11.6 pts `Hit@1`**) and added ~3.6s latency — demonstrating why domain-matched evaluation matters before adding complexity.

## End-to-End GenAI & Citation Groundedness Results (15 Real Issues, Groq `openai/gpt-oss-120b`)

| Pipeline | `Hit@1` | `Hit@3` | `Recall@3` | Real File % | Verified Quote % | Line-Match % (±5) | Avg Tokens | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot LLM (No RAG) | 73.3% | 80.0% | 71.1% | 91.1% | 0.0% | 0.0% | 1,286 | 1,766 |
| **AST-RAG (`ast_dense`, top-5)** | **86.7%** | **86.7%** | **71.1%** | **100.0%** | **86.7%** | **60.0%** | 3,421 | 11,233 |

*Notes:*
- **Real File %:** Zero-shot hallucinated non-existent Flask paths (`8.9%` invalid); AST-RAG reached **100.0%** real repository files.
- **Verified Quote %:** Zero-shot emitted `0` verbatim citations (unable to inspect actual source); AST-RAG produced verbatim-verified code quotes averaging **86.7%** across all 15 issues (with **60.0%** matching within ±5 lines).
- **Trade-off:** Grounding adds ~2.7× total tokens and higher latency (Groq free-tier TPM throttling contributed to multi-second waits on consecutive reasoning calls). All responses are cached in `data/llm_cache.json`.
