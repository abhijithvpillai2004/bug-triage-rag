"""Streamlit Demo UI for Codebase-Aware Bug & PR Triage Engine.

Works standalone (imports src/ directly) OR through a running FastAPI server.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path
from typing import Any

import altair as alt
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
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global dark surface */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #0B1020;
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0E1426;
        border-right: 1px solid rgba(148, 163, 184, 0.16);
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stToolbar"] {
        opacity: 0.45;
    }
    /* Keeps full 4-sided header border clear below Streamlit's top toolbar */
    .block-container {
        padding-top: 3.35rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }

    /* Header box */
    .app-header {
        position: relative;
        overflow: hidden;
        background: linear-gradient(125deg, #161F3F 0%, #0F2336 55%, #0F2929 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 12px;
        padding: 1.5rem 1.75rem 1.25rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 28px rgba(15, 23, 42, 0.45);
    }
    .app-header::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #6366F1 0%, #06B6D4 55%, #10B981 100%);
    }
    .header-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
        margin-bottom: 0.45rem;
    }
    .header-title-group {
        display: flex;
        align-items: baseline;
        gap: 0.65rem;
        flex-wrap: wrap;
    }
    .header-title {
        font-size: 1.78rem;
        font-weight: 700;
        color: #F1F5F9;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }
    .header-version {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: #A5B4FC;
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(99, 102, 241, 0.36);
        border-radius: 5px;
        padding: 0.12rem 0.45rem;
    }
    .header-status {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        background: rgba(11, 16, 32, 0.72);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
    }
    .status-rag { color: #6EE7B7; border-color: rgba(16, 185, 129, 0.38); }
    .status-rag .status-dot { background: #10B981; }
    .status-zero { color: #FCD34D; border-color: rgba(245, 158, 11, 0.38); }
    .status-zero .status-dot { background: #F59E0B; }

    .header-subtitle {
        font-size: 0.94rem;
        color: #94A3B8;
        margin: 0 0 1rem 0;
        line-height: 1.45;
    }
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.65rem 1.35rem;
        padding-top: 0.85rem;
        border-top: 1px solid rgba(148, 163, 184, 0.16);
        font-size: 0.8rem;
    }
    .meta-item {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
    }
    .meta-key {
        color: #64748B;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        font-size: 0.68rem;
    }
    .meta-val {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        color: #E2E8F0;
        font-size: 0.79rem;
        font-weight: 500;
    }

    /* Primary Analyze button */
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #4F46E5 0%, #0284C7 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 9px !important;
        padding: 0.58rem 1.45rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.32) !important;
        transition: transform 0.14s ease, box-shadow 0.14s ease, filter 0.14s ease !important;
    }
    button[kind="primary"] p,
    button[data-testid="stBaseButton-primary"] p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    button[kind="primary"]:hover:not(:disabled),
    button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
        transform: translateY(-1px) !important;
        box-shadow: 0 7px 20px rgba(14, 165, 233, 0.38) !important;
        filter: brightness(1.06) !important;
    }
    button[kind="primary"]:active:not(:disabled),
    button[data-testid="stBaseButton-primary"]:active:not(:disabled) {
        transform: translateY(0px) !important;
        box-shadow: 0 2px 8px rgba(79, 70, 229, 0.28) !important;
    }
    button[kind="primary"]:disabled,
    button[data-testid="stBaseButton-primary"]:disabled {
        opacity: 0.45 !important;
        box-shadow: none !important;
    }

    /* KPI cards */
    .kpi-card {
        background: #11182C;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.25);
    }
    .kpi-label {
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        font-weight: 700;
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #F1F5F9;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        font-size: 0.72rem;
        color: #64748B;
        margin-top: 0.22rem;
    }
    .tone-high { color: #34D399; }
    .tone-medium { color: #FBBF24; }
    .tone-low { color: #94A3B8; }
    .tone-warn { color: #F87171; }

    /* Diagnosis panels */
    .panel-card {
        background: #11182C;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.25);
    }
    .panel-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.45rem;
    }
    .panel-body {
        font-size: 0.93rem;
        line-height: 1.58;
        color: #F1F5F9;
        margin: 0;
    }

    /* File rows */
    .file-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        background: #0D1324;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.4rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.82rem;
        color: #F1F5F9;
    }
    .badge {
        font-family: sans-serif;
        font-size: 0.69rem;
        font-weight: 600;
        padding: 0.16rem 0.52rem;
        border-radius: 6px;
        white-space: nowrap;
    }
    .badge-ok { background: rgba(16, 185, 129, 0.14); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.32); }
    .badge-warn { background: rgba(245, 158, 11, 0.14); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.32); }
    .badge-bad { background: rgba(239, 68, 68, 0.14); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.32); }
    .badge-neutral { background: rgba(148, 163, 184, 0.12); color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.22); }

    /* Citation header */
    .cit-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.4rem;
        font-size: 0.82rem;
    }
    .cit-path {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-weight: 600;
        color: #A5B4FC;
    }
    .cit-meta {
        color: #64748B;
        font-size: 0.76rem;
    }

    /* Repository section header (GitHub-style inline SVG icon + emerald repo name) */
    .repo-banner {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 0.6rem 0 0.9rem 0;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    }
    .repo-icon-box {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 30px;
        height: 30px;
        border-radius: 7px;
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(99, 102, 241, 0.36);
        color: #A5B4FC;
        flex-shrink: 0;
    }
    .repo-name {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 1.15rem;
        font-weight: 700;
        color: #34D399;
        letter-spacing: -0.01em;
    }
    .repo-chip {
        font-size: 0.72rem;
        font-weight: 600;
        color: #94A3B8;
        background: #0D1324;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 999px;
        padding: 0.14rem 0.55rem;
    }

    /* Sidebar stack info */
    .sidebar-stack {
        font-size: 0.78rem;
        color: #94A3B8;
        line-height: 1.65;
    }
    .sidebar-stack code {
        background: #0D1324;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 4px;
        padding: 0.08rem 0.3rem;
        font-size: 0.74rem;
        color: #F1F5F9;
    }

    /* Hide default Streamlit footer/menu noise */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
"""

REPO_SVG = (
    '<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">'
    '<path d="M2 2.5A2.5 2.5 0 0 1 4.5 0h8.75a.75.75 0 0 1 .75.75v12.5a.75.75 0 0 1-.75.75h-2.5a.75.75 0 0 1 0-1.5h1.75v-2h-8a1 1 0 0 0-.714 1.7.75.75 0 1 1-1.072 1.05A2.495 2.495 0 0 1 2 11.5Zm10.5-1h-8a1 1 0 0 0-1 1v6.708A2.486 2.486 0 0 1 4.5 9h8ZM5 12.25a.25.25 0 0 1 .25-.25h3.5a.25.25 0 0 1 .25.25v3.25a.25.25 0 0 1-.4.2l-1.45-1.087a.249.249 0 0 0-.3 0L5.4 15.7a.25.25 0 0 1-.4-.2Z"/>'
    "</svg>"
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


def render_kpi(col: Any, label: str, value: str, sub: str = "", value_class: str = "") -> None:
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value {value_class}">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_grouped_bar_chart(
    df: pd.DataFrame,
    category_col: str,
    value_cols: list[tuple[str, str]],
    height: int = 290,
) -> None:
    """Render a dark-themed grouped Altair bar chart."""
    rename_map = {col: label for col, label in value_cols}
    melted = df[[category_col, *[c for c, _ in value_cols]]].melt(
        id_vars=[category_col],
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map(rename_map)

    color_range = ["#4F46E5", "#10B981", "#06B6D4", "#F59E0B"][: len(value_cols)]
    bars = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                f"{category_col}:N",
                title=None,
                axis=alt.Axis(labelAngle=-12, labelLimit=180, labelColor="#CBD5E1"),
            ),
            xOffset="Metric:N",
            y=alt.Y(
                "Score:Q",
                title="Percentage (%)",
                scale=alt.Scale(domain=[0, 108]),
                axis=alt.Axis(
                    labelColor="#94A3B8",
                    titleColor="#94A3B8",
                    gridColor="rgba(148,163,184,0.12)",
                ),
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(range=color_range),
                legend=alt.Legend(orient="top", title=None, labelColor="#CBD5E1"),
            ),
            tooltip=[category_col, "Metric", alt.Tooltip("Score:Q", format=".1f")],
        )
        .properties(height=height)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )
    st.altair_chart(bars, use_container_width=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    provider, model = resolve_provider_and_model()
    available_repos = list_configured_repos()

    # Sidebar controls
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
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
        use_rag = st.toggle(
            "Enable AST-RAG Context",
            value=True,
            help="Turn off to compare against Zero-shot LLM without retrieved code.",
        )

        st.divider()
        backend_mode = st.radio("Execution Mode", ["Local (direct import)", "FastAPI Server"], index=0)
        api_url = "http://127.0.0.1:8000"
        if backend_mode == "FastAPI Server":
            api_url = st.text_input("FastAPI Base URL", value=api_url)
            try:
                h = requests.get(f"{api_url.rstrip('/')}/health", timeout=2).json()
                st.success(f"API online (`{h.get('provider')}` / `{h.get('model')}`)")
            except Exception:  # noqa: BLE001
                st.warning("API unreachable — start with `uvicorn src.api:app --port 8000`")

        st.divider()
        st.markdown(
            "<div class='sidebar-stack'>"
            "<b>Stack</b><br/>"
            "• Embeddings: <code>bge-small-en-v1.5</code> (CPU)<br/>"
            "• Search: <code>FAISS</code> + <code>BM25</code> + RRF<br/>"
            "• Verifier: exact source-file audit<br/>"
            "• Cache: <code>data/llm_cache.json</code>"
            "</div>",
            unsafe_allow_html=True,
        )

    # Header banner
    status_html = (
        '<span class="header-status status-rag"><span class="status-dot"></span>AST-RAG Active</span>'
        if use_rag
        else '<span class="header-status status-zero"><span class="status-dot"></span>Zero-shot (No RAG)</span>'
    )
    st.markdown(
        f"""
        <div class="app-header">
            <div class="header-top">
                <div class="header-title-group">
                    <span class="header-title">Bug Triage RAG</span>
                    <span class="header-version">v0.2</span>
                </div>
                {status_html}
            </div>
            <div class="header-subtitle">
                AST-aware code retrieval, structured root-cause analysis, and deterministic citation auditing.
            </div>
            <div class="meta-strip">
                <span class="meta-item"><span class="meta-key">Repo</span><span class="meta-val">{html.escape(selected_repo)}</span></span>
                <span class="meta-item"><span class="meta-key">Model</span><span class="meta-val">{html.escape(provider)}/{html.escape(model)}</span></span>
                <span class="meta-item"><span class="meta-key">Retriever</span><span class="meta-val">{html.escape(mode)}</span></span>
                <span class="meta-item"><span class="meta-key">Top-K</span><span class="meta-val">{top_k}</span></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_workbench, tab_benchmarks, tab_about = st.tabs(
        ["Workbench", "Benchmarks", "Architecture"]
    )

    # ---------------- TAB 1: WORKBENCH ----------------
    with tab_workbench:
        input_options = (
            [f"Pick a Real `{selected_repo}` GitHub Issue", "Paste Custom Bug Report"]
            if issues
            else ["Paste Custom Bug Report"]
        )
        source_choice = st.radio("Bug Report Input", input_options, horizontal=True)

        selected_issue: dict[str, Any] | None = None
        query_text = ""

        if source_choice.startswith("Pick a Real") and issues:
            labels = {f"#{i['issue_number']} — {i['issue_title'][:78]}": i for i in issues}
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
                height=140,
                placeholder="Describe the bug symptoms, error message, or traceback without needing to mention file paths...",
            )

        if st.button("Analyze Bug Report", type="primary", disabled=not query_text.strip()):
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
            with st.spinner("Retrieving relevant code and auditing LLM citations..."):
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

            # KPI row
            conf = str(report.get("confidence", "—")).upper()
            conf_cls = "tone-high" if conf == "HIGH" else ("tone-medium" if conf == "MEDIUM" else "tone-low")
            k1, k2, k3, k4, k5 = st.columns(5)
            render_kpi(k1, "Confidence", conf, "Model self-rating", conf_cls)
            render_kpi(k2, "Retrieval", f"{result['retrieval_ms']:.1f} ms", f"top-{top_k} · {mode}" if use_rag else "RAG disabled")
            render_kpi(
                k3,
                "LLM Latency",
                "CACHED" if result["cached"] else f"{result['llm_latency_ms']:.0f} ms",
                "Loaded from disk" if result["cached"] else result["provider"],
                "tone-high" if result["cached"] else "",
            )
            render_kpi(k4, "Tokens", f"{result['total_tokens']:,}", "Prompt + completion")
            if audit and audit.get("n_citations", 0) > 0:
                q_pct = audit["quote_grounded_rate"] * 100
                q_cls = "tone-high" if q_pct >= 99 else ("tone-medium" if q_pct >= 50 else "tone-warn")
                render_kpi(k5, "Verified Quotes", f"{q_pct:.0f}%", f"{audit['verified_quotes']}/{audit['n_citations']} exact match", q_cls)
            else:
                render_kpi(k5, "Verified Quotes", "0", "No citations emitted", "tone-warn" if not use_rag else "tone-low")

            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

            # Ground-truth PR banner
            if gt_files and pred_score:
                if pred_score["hit1"] == 1.0:
                    st.success(f"🎯 **Hit@1!** Top predicted file matches the real fix PR: `{', '.join(gt_files)}`")
                elif pred_score["hit3"] == 1.0:
                    st.info(f"✅ **Hit@3!** Correct file found in top 3 predictions. Real fix PR: `{', '.join(gt_files)}`")
                else:
                    st.warning(f"❌ **Miss.** Real fix PR modified: `{', '.join(gt_files)}`")

            left, right = st.columns([1.15, 1], gap="large")

            with left:
                hyp = html.escape(report.get("root_cause_hypothesis", ""))
                fix = html.escape(report.get("suggested_fix_direction", ""))
                st.markdown(
                    f"""
                    <div class="panel-card">
                        <div class="panel-title">Root Cause Hypothesis</div>
                        <p class="panel-body">{hyp}</p>
                    </div>
                    <div class="panel-card">
                        <div class="panel-title">Suggested Fix Direction</div>
                        <p class="panel-body">{fix}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("<div class='panel-title' style='margin-top:0.5rem;'>Suspected Files</div>", unsafe_allow_html=True)
                for rank, fp in enumerate(report.get("suspected_files", []), start=1):
                    is_gt = fp in gt_files
                    exists = (paths.repo_dir / fp).is_file() if paths.repo_dir.exists() else True
                    if is_gt:
                        badge = '<span class="badge badge-ok">🎯 Real Fix PR</span>'
                    elif not exists:
                        badge = '<span class="badge badge-bad">⚠️ Not Found</span>'
                    else:
                        badge = '<span class="badge badge-neutral">Verified Path</span>'
                    st.markdown(
                        f'<div class="file-row"><span>{rank}. {html.escape(fp)}</span>{badge}</div>',
                        unsafe_allow_html=True,
                    )

            with right:
                st.markdown("<div class='panel-title'>Code Citations (Programmatically Audited)</div>", unsafe_allow_html=True)
                citations = report.get("citations", [])
                details = audit.get("details", []) if audit else []
                if not citations:
                    st.info("No code citations returned (typical when RAG context is disabled).")
                for idx, cit in enumerate(citations):
                    d = details[idx] if idx < len(details) else {}
                    if d.get("quote_in_range"):
                        badge = '<span class="badge badge-ok">✅ Verified · Line Match</span>'
                    elif d.get("quote_in_file"):
                        badge = '<span class="badge badge-warn">🟡 Verified · Line Offset</span>'
                    else:
                        badge = '<span class="badge badge-bad">❌ Unverified</span>'

                    sym = html.escape(cit.get("symbol_name") or "snippet")
                    with st.container(border=True):
                        st.markdown(
                            f"""
                            <div class="cit-header">
                                <div>
                                    <span class="cit-path">{html.escape(cit['file_path'])}</span><br/>
                                    <span class="cit-meta">{sym} · lines {cit['start_line']}–{cit['end_line']}</span>
                                </div>
                                {badge}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.code(cit.get("quote", ""), language="python")

            if result.get("retrieved_chunks"):
                with st.expander(f"Inspect {len(result['retrieved_chunks'])} retrieved AST chunks"):
                    df_chunks = pd.DataFrame(result["retrieved_chunks"])
                    st.dataframe(df_chunks, use_container_width=True, hide_index=True)

    # ---------------- TAB 2: BENCHMARKS ----------------
    with tab_benchmarks:
        bench_repos = [
            slug for slug in available_repos
            if load_json(get_repo_paths(slug).retrieval_eval_path)
            or load_json(get_repo_paths(slug).triage_eval_path)
        ]
        if not bench_repos:
            st.info("No saved benchmark files found yet. Run `python -m src.eval_retrieval` to populate charts.")
        for repo_slug in bench_repos:
            rp = get_repo_paths(repo_slug)
            ret_data = load_json(rp.retrieval_eval_path)
            tri_data = load_json(rp.triage_eval_path)
            n_ret = ret_data["summary"][0].get("n_issues", 0) if (ret_data and ret_data.get("summary")) else 0
            chip_html = f'<span class="repo-chip">{n_ret} real issues</span>' if n_ret else ""
            st.markdown(
                f"""
                <div class="repo-banner">
                    <span class="repo-icon-box">{REPO_SVG}</span>
                    <span class="repo-name">{html.escape(repo_slug)}</span>
                    {chip_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            c_left, c_right = st.columns(2, gap="large")
            with c_left:
                st.markdown("#### Retrieval Ablation (60 Real Issues)")
                if ret_data and ret_data.get("summary"):
                    df_ret = pd.DataFrame(ret_data["summary"])
                    render_grouped_bar_chart(
                        df_ret,
                        "label",
                        [("hit1", "Hit@1"), ("hit5", "Hit@5"), ("recall5", "Recall@5")],
                    )
                    st.dataframe(
                        df_ret[["label", "hit1", "hit5", "recall5", "mrr", "avg_latency_ms"]].rename(
                            columns={
                                "label": "Strategy",
                                "hit1": "Hit@1 %",
                                "hit5": "Hit@5 %",
                                "recall5": "Recall@5 %",
                                "mrr": "MRR",
                                "avg_latency_ms": "Latency ms",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info(f"Run `python -m src.eval_retrieval --repo {repo_slug}`")

            with c_right:
                st.markdown("#### Zero-shot vs. AST-RAG Citation Audit")
                if tri_data and tri_data.get("summary"):
                    df_tri = pd.DataFrame(tri_data["summary"])
                    render_grouped_bar_chart(
                        df_tri,
                        "label",
                        [
                            ("hit1", "Hit@1"),
                            ("file_exists_pct", "Real File %"),
                            ("quote_grounded_pct", "Verified Quote %"),
                            ("line_grounded_pct", "Line Match ±5"),
                        ],
                    )
                    cols = [
                        c for c in [
                            "label", "n_issues", "hit1", "hit3",
                            "file_exists_pct", "quote_grounded_pct", "line_grounded_pct", "avg_tokens",
                        ]
                        if c in df_tri.columns
                    ]
                    st.dataframe(
                        df_tri[cols].rename(
                            columns={
                                "label": "Pipeline",
                                "n_issues": "n",
                                "hit1": "Hit@1 %",
                                "hit3": "Hit@3 %",
                                "file_exists_pct": "Real File %",
                                "quote_grounded_pct": "Quotes %",
                                "line_grounded_pct": "Line ±5 %",
                                "avg_tokens": "Tokens",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info(f"Run `python -m src.eval_triage --repo {repo_slug} --limit 30`")

            st.divider()

    # ---------------- TAB 3: ARCHITECTURE ----------------
    with tab_about:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">End-to-End Pipeline</div>
                <p class="panel-body">
                    Offline indexing separates <b>AST chunking &amp; embedding</b> from fast online querying.
                    Every generated citation is checked deterministically against the real source file on disk.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.code(
            "GitHub Bug Report / Custom Description\n"
            "      │\n"
            "      ▼\n"
            "AST-Aware Chunker (Python `ast`: functions, methods, class headers + line ranges)\n"
            "      │\n"
            "      ▼\n"
            "Local Retrieval (FAISS `bge-small-en-v1.5` + code-aware BM25 + RRF / Rerank)\n"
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
        a1, a2, a3 = st.columns(3)
        render_kpi(a1, "Eval Issues", "120", "60 Flask + 60 Tox real PR pairs")
        render_kpi(a2, "LLM Audits", "150", "45×2 Flask + 30×2 Tox (Groq)", "tone-high")
        render_kpi(a3, "Citation Proof", "92–95%", "Verbatim-verified vs. 0% zero-shot", "tone-high")


if __name__ == "__main__":
    main()
