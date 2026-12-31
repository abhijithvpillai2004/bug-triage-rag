"""Day 9: Streamlit Demo UI for Codebase-Aware Bug & PR Triage Engine.

Works standalone (imports src/ directly) OR through a running FastAPI server.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_repo_paths, list_configured_repos
from src.eval_triage import score_prediction, verify_citations
from src.retrieval import CodeRetriever
from src.triage import generate_triage, resolve_provider_and_model

st.set_page_config(
    page_title="Bug Triage RAG",
    page_icon="🔍",
    layout="wide",
)

MODE_OPTIONS = {
    "AST + Hybrid (BM25 + FAISS + RRF)": "ast_hybrid",
    "AST + Dense (FAISS) — Fastest": "ast_dense",
    "Fixed-size + Dense (FAISS) — Baseline": "fixed_dense",
    "AST + Sparse (BM25)": "ast_bm25",
    "AST + Hybrid + Cross-Encoder Rerank": "ast_hybrid_rerank",
}


@st.cache_resource(show_spinner="Loading local embedding model & indexes...")
def load_retriever(repo_slug: str) -> CodeRetriever:
    return CodeRetriever(index_root=get_repo_paths(repo_slug).index_dir)


def load_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def run_triage_via_api(api_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(f"{api_url.rstrip('/')}/triage", json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()


def run_triage_local(payload: dict[str, Any]) -> dict[str, Any]:
    repo_slug = payload["repo"]
    paths = get_repo_paths(repo_slug)
    query = payload["query"]
    mode = payload["mode"]
    top_k = payload["top_k"]
    use_rag = payload["use_rag"]
    issue_num = payload.get("issue_number")
    gt_files = payload.get("ground_truth_files")

    chunks = []
    retrieval_ms = 0.0
    if use_rag:
        import time

        retriever = load_retriever(repo_slug)
        t0 = time.perf_counter()
        chunks = retriever.retrieve(query=query, mode=mode, top_k=top_k)
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    res = generate_triage(query=query, chunks=chunks, use_rag=use_rag, repo_slug=repo_slug)
    report = res["report"]
    audit = verify_citations(report, repo_root=paths.repo_dir) if paths.repo_dir.exists() else None
    pred_score = score_prediction(report.get("suspected_files", []), gt_files) if gt_files else None

    return {
        "repo": repo_slug,
        "issue_number": issue_num,
        "mode": mode,
        "use_rag": use_rag,
        "provider": res["provider"],
        "model": res["model"],
        "cached": res["cached"],
        "retrieval_ms": retrieval_ms,
        "llm_latency_ms": res["latency_ms"],
        "total_tokens": res["tokens"].get("total_tokens", 0),
        "report": report,
        "retrieved_chunks": res["retrieved_chunks"],
        "citation_audit": audit,
        "ground_truth_files": gt_files,
        "prediction_score": pred_score,
    }


def main() -> None:
    provider, model = resolve_provider_and_model()
    available_repos = list_configured_repos()

    st.title("🔍 Codebase-Aware Bug & PR Triage Engine")

    # Sidebar controls
    with st.sidebar:
        st.header("Settings")
        selected_repo = st.selectbox(
            "Target Repository",
            available_repos,
            index=available_repos.index("tox-dev/tox") if "tox-dev/tox" in available_repos else 0,
        )
        paths = get_repo_paths(selected_repo)
        issues = load_json(paths.eval_path) or []

        default_mode_idx = 0 if selected_repo == "tox-dev/tox" else 1
        mode_label = st.selectbox("Retrieval Strategy", list(MODE_OPTIONS.keys()), index=default_mode_idx)
        mode = MODE_OPTIONS[mode_label]
        top_k = st.slider("Top-K Code Snippets", min_value=3, max_value=8, value=5)
        use_rag = st.toggle("Enable AST-RAG Context", value=True, help="Turn off to compare against Zero-shot LLM")

        st.divider()
        backend_mode = st.radio(
            "Execution Mode",
            ["Local (direct import)", "FastAPI Server"],
            index=0,
        )
        api_url = "http://127.0.0.1:8000"
        if backend_mode == "FastAPI Server":
            api_url = st.text_input("FastAPI Base URL", value=api_url)
            try:
                h = requests.get(f"{api_url.rstrip('/')}/health", timeout=2).json()
                st.success(f"API online (`{h.get('provider')}` / `{h.get('model')}`)")
            except Exception:  # noqa: BLE001
                st.warning("API unreachable — start with `uvicorn src.api:app --port 8000`")

        st.divider()
        st.markdown("**Local-first & Free:**\n- Embeddings: `bge-small-en-v1.5` (CPU)\n- Search: `FAISS` + `BM25`\n- Cache: `data/llm_cache.json`")

    st.caption(
        f"Active repo: `{selected_repo}` · LLM: `{provider} / {model}` · "
        "AST chunking + FAISS/BM25 + Deterministic Citation Verification"
    )

    tab_workbench, tab_benchmarks, tab_about = st.tabs(
        ["🛠️ Bug Triage Workbench", "📊 Benchmarks & Ablations", "📖 How It Works"]
    )

    # ---------------- TAB 1: WORKBENCH ----------------
    with tab_workbench:
        input_options = (
            [f"Pick a Real `{selected_repo}` GitHub Issue", "Paste Custom Bug Report"]
            if issues
            else ["Paste Custom Bug Report"]
        )
        source_choice = st.radio(
            "Bug Report Input",
            input_options,
            horizontal=True,
        )

        selected_issue: dict[str, Any] | None = None
        query_text = ""

        if source_choice.startswith("Pick a Real") and issues:
            # Prefer showing cached/benchmarked issues at the top
            labels = {
                f"#{i['issue_number']} — {i['issue_title'][:75]}": i
                for i in issues
            }
            chosen_label = st.selectbox("Select issue", list(labels.keys()), index=2 if len(labels) > 2 else 0)
            selected_issue = labels[chosen_label]
            query_text = f"{selected_issue['issue_title']}\n\n{selected_issue['issue_body']}"

            with st.expander("View full issue description & actual fix PR", expanded=False):
                st.markdown(selected_issue["issue_body"])
                st.markdown(
                    f"**Actual fix PR `#{selected_issue['pr_number']}` files:** "
                    + ", ".join(f"`{f}`" for f in selected_issue["ground_truth_files"])
                )
        else:
            query_text = st.text_area(
                "Paste a bug description or traceback",
                height=160,
                placeholder="Example: Calling add_url_rule with provide_automatic_options=None ignores the view_func attribute when PROVIDE_AUTOMATIC_OPTIONS config is False...",
            )

        if st.button("🚀 Analyze Bug Report", type="primary", disabled=not query_text.strip()):
            payload = {
                "repo": selected_repo,
                "query": query_text,
                "issue_number": selected_issue["issue_number"] if selected_issue else None,
                "mode": mode,
                "top_k": top_k,
                "use_rag": use_rag,
                "verify": True,
                "ground_truth_files": selected_issue["ground_truth_files"] if selected_issue else None,
            }
            with st.spinner("Retrieving relevant code and generating cited triage report..."):
                try:
                    if backend_mode == "FastAPI Server":
                        api_payload = {k: v for k, v in payload.items() if k != "ground_truth_files"}
                        result = run_triage_via_api(api_url, api_payload)
                    else:
                        result = run_triage_local(payload)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Triage failed: {exc}")
                    st.stop()

            report = result["report"]
            audit = result.get("citation_audit") or {}
            gt_files = result.get("ground_truth_files") or []
            pred_score = result.get("prediction_score")

            # Top metrics bar
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Confidence", report.get("confidence", "—").upper())
            m2.metric("Retrieval", f"{result['retrieval_ms']:.1f} ms")
            m3.metric("LLM Latency", "cached" if result["cached"] else f"{result['llm_latency_ms']:.0f} ms")
            m4.metric("Tokens", f"{result['total_tokens']:,}")
            if audit and audit.get("n_citations", 0) > 0:
                m5.metric("Verified Quotes", f"{audit['quote_grounded_rate']*100:.0f}%")
            else:
                m5.metric("Verified Quotes", "0 quotes")

            # Real PR comparison if using a real eval issue
            if gt_files and pred_score:
                if pred_score["hit1"] == 1.0:
                    st.success(f"🎯 **Hit@1!** Top predicted file matches real fix PR files: `{', '.join(gt_files)}`")
                elif pred_score["hit3"] == 1.0:
                    st.info(f"✅ **Hit@3!** Correct file found in top 3 predictions. Real fix PR: `{', '.join(gt_files)}`")
                else:
                    st.warning(f"❌ **Miss.** Real fix PR modified: `{', '.join(gt_files)}`")

            left, right = st.columns([1.2, 1])

            with left:
                st.subheader("Root Cause Hypothesis")
                st.write(report.get("root_cause_hypothesis", ""))

                st.subheader("Suggested Fix Direction")
                st.write(report.get("suggested_fix_direction", ""))

                st.subheader("Suspected Files")
                for rank, fp in enumerate(report.get("suspected_files", []), start=1):
                    is_gt = fp in gt_files
                    exists = (paths.repo_dir / fp).is_file() if paths.repo_dir.exists() else True
                    tag = " · 🎯 real fix PR" if is_gt else (" · ⚠️ file not found" if not exists else "")
                    st.markdown(f"{rank}. `{fp}`{tag}")

            with right:
                st.subheader("Code Citations (Programmatically Audited)")
                citations = report.get("citations", [])
                details = audit.get("details", []) if audit else []
                if not citations:
                    st.info("No code citations returned (typical when RAG context is disabled).")
                for idx, cit in enumerate(citations):
                    d = details[idx] if idx < len(details) else {}
                    if d.get("quote_in_range"):
                        badge = "✅ Verified quote & line range"
                    elif d.get("quote_in_file"):
                        badge = "🟡 Verified quote (line offset)"
                    else:
                        badge = "❌ Unverified quote"

                    with st.container(border=True):
                        st.markdown(
                            f"**`{cit['file_path']}`** (`{cit.get('symbol_name') or 'snippet'}` "
                            f"· lines {cit['start_line']}–{cit['end_line']}) — {badge}"
                        )
                        st.code(cit.get("quote", ""), language="python")

            if result.get("retrieved_chunks"):
                with st.expander(f"Inspect {len(result['retrieved_chunks'])} retrieved AST chunks"):
                    df_chunks = pd.DataFrame(result["retrieved_chunks"])
                    st.dataframe(df_chunks, use_container_width=True, hide_index=True)

    # ---------------- TAB 2: BENCHMARKS ----------------
    with tab_benchmarks:
        for repo_slug in available_repos:
            rp = get_repo_paths(repo_slug)
            st.header(f"Repository: `{repo_slug}`")

            ret_data = load_json(rp.retrieval_eval_path)
            st.subheader(f"Retrieval Ablation (60 Real Issues — `{repo_slug}`)")
            if ret_data and ret_data.get("summary"):
                df_ret = pd.DataFrame(ret_data["summary"])
                st.dataframe(
                    df_ret[["label", "hit1", "hit5", "recall5", "mrr", "avg_latency_ms"]].rename(
                        columns={
                            "label": "Strategy",
                            "hit1": "Hit@1 (%)",
                            "hit5": "Hit@5 (%)",
                            "recall5": "Recall@5 (%)",
                            "mrr": "MRR",
                            "avg_latency_ms": "Avg Latency (ms)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.bar_chart(df_ret.set_index("label")[["hit1", "hit5", "recall5"]])
            else:
                st.info(f"Run `python -m src.eval_retrieval --repo {repo_slug}` to generate retrieval results.")

            tri_data = load_json(rp.triage_eval_path)
            st.subheader(f"End-to-End GenAI & Citation Audit (`{repo_slug}`)")
            if tri_data and tri_data.get("summary"):
                df_tri = pd.DataFrame(tri_data["summary"])
                cols = [c for c in ["label", "n_issues", "hit1", "hit3", "recall3", "file_exists_pct", "quote_grounded_pct", "line_grounded_pct", "avg_tokens", "avg_latency_ms"] if c in df_tri.columns]
                st.dataframe(
                    df_tri[cols].rename(
                        columns={
                            "label": "Pipeline",
                            "n_issues": "n",
                            "hit1": "Hit@1 (%)",
                            "hit3": "Hit@3 (%)",
                            "recall3": "Recall@3 (%)",
                            "file_exists_pct": "Real File (%)",
                            "quote_grounded_pct": "Verified Quote (%)",
                            "line_grounded_pct": "Line Match ±5 (%)",
                            "avg_tokens": "Avg Tokens",
                            "avg_latency_ms": "Avg Latency (ms)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.bar_chart(
                    df_tri.set_index("label")[
                        ["hit1", "file_exists_pct", "quote_grounded_pct", "line_grounded_pct"]
                    ]
                )
            else:
                st.info(f"Run `python -m src.eval_triage --repo {repo_slug} --limit 30` to generate triage results.")

            st.divider()

    # ---------------- TAB 3: ABOUT ----------------
    with tab_about:
        st.subheader("Pipeline Architecture")
        st.code(
            "GitHub Bug Report\n"
            "      │\n"
            "      ▼\n"
            "AST-Aware Chunker (Python `ast`: functions, methods, class headers + line ranges)\n"
            "      │\n"
            "      ▼\n"
            "Local Retrieval (FAISS `bge-small-en-v1.5` + code-aware BM25 + optional RRF/Rerank)\n"
            "      │  (Top-K relevant code snippets)\n"
            "      ▼\n"
            "LLM Triage Generator (Groq `openai/gpt-oss-120b` / optional Gemini + disk cache)\n"
            "      │  (Strict Pydantic JSON schema)\n"
            "      ▼\n"
            "Deterministic Citation Auditor (verifies file paths, verbatim quotes & ±5 line range)\n"
            "      │\n"
            "      ▼\n"
            "FastAPI Backend (/triage, /issues, /eval-summary, /health) + Streamlit Workbench",
            language="text",
        )
        st.markdown(
            "**Evaluation Ground Truth:** 60 closed `pallets/flask` bug issues linked directly to merged fix PRs "
            "(1–3 modified `.py` source files, zero synthetic/staged labels)."
        )


if __name__ == "__main__":
    main()
