"""Day 8: FastAPI backend for Codebase-Aware Bug & PR Triage RAG.

Endpoints:
  GET  /health        - Service status, index readiness, active provider/model (no secrets)
  GET  /issues        - Sample real GitHub bug issues from data/eval_issues.json
  GET  /eval-summary  - Retrieval & end-to-end citation evaluation summaries
  POST /triage        - Retrieve code + generate cited triage report + verify citations

Run locally:
    uvicorn src.api:app --reload --port 8000
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    DATA_DIR,
    LLM_CACHE_PATH,
    TARGET_REPO,
    get_repo_paths,
    list_configured_repos,
)
from src.eval_triage import score_prediction, verify_citations
from src.retrieval import CodeRetriever
from src.triage import generate_triage, resolve_provider_and_model

RetrievalMode = Literal[
    "ast_dense",
    "ast_hybrid",
    "fixed_dense",
    "ast_bm25",
    "ast_hybrid_rerank",
]

app = FastAPI(
    title="Bug Triage RAG API",
    description="Multi-repo codebase-aware bug & PR triage powered by AST chunking, FAISS/BM25, and Groq/Gemini.",
    version="0.2.0",
)


class TriageRequest(BaseModel):
    repo: str = Field(default=TARGET_REPO, description="Indexed GitHub repo slug (e.g. pallets/flask, tox-dev/tox)")
    query: str = Field(default="", description="Bug report title and description")
    issue_number: int | None = Field(
        default=None,
        description="Optional issue number from eval_issues.json (auto-fills query and enables GT scoring)",
    )
    mode: RetrievalMode = Field(default="ast_hybrid", description="Retrieval strategy")
    top_k: int = Field(default=5, ge=1, le=10, description="Number of code chunks to retrieve")
    use_rag: bool = Field(default=True, description="Disable to compare against Zero-shot LLM")
    provider: Literal["groq", "gemini"] | None = Field(default=None)
    verify: bool = Field(default=True, description="Deterministically verify cited files/quotes on disk")


class TriageResponse(BaseModel):
    repo: str
    issue_number: int | None
    mode: str
    use_rag: bool
    provider: str
    model: str
    cached: bool
    retrieval_ms: float
    llm_latency_ms: float
    total_tokens: int
    report: dict[str, Any]
    retrieved_chunks: list[dict[str, Any]]
    citation_audit: dict[str, Any] | None = None
    ground_truth_files: list[str] | None = None
    prediction_score: dict[str, float] | None = None


@lru_cache(maxsize=4)
def get_retriever(repo_slug: str = TARGET_REPO) -> CodeRetriever:
    paths = get_repo_paths(repo_slug)
    return CodeRetriever(index_root=paths.index_dir)


def _read_json_if_exists(path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _load_eval_issues(repo_slug: str = TARGET_REPO) -> list[dict[str, Any]]:
    data = _read_json_if_exists(get_repo_paths(repo_slug).eval_path)
    return data if isinstance(data, list) else []


@app.get("/health")
def health() -> dict[str, Any]:
    provider, model = resolve_provider_and_model()
    cache = _read_json_if_exists(LLM_CACHE_PATH)
    repos = list_configured_repos()
    repo_status = {}
    for slug in repos:
        p = get_repo_paths(slug)
        repo_status[slug] = {
            "fixed_index": (p.index_dir / "fixed" / "faiss.index").exists(),
            "ast_index": (p.index_dir / "ast" / "faiss.index").exists(),
            "eval_issues": len(_load_eval_issues(slug)),
        }
    return {
        "status": "ok",
        "available_repos": repos,
        "target_repo": TARGET_REPO,
        "provider": provider,
        "model": model,
        "repos": repo_status,
        "cached_llm_responses": len(cache) if isinstance(cache, dict) else 0,
    }


@app.get("/issues")
def list_issues(repo: str = TARGET_REPO, limit: int = 60) -> list[dict[str, Any]]:
    issues = _load_eval_issues(repo)[: max(1, min(limit, 200))]
    return [
        {
            "issue_number": i["issue_number"],
            "pr_number": i["pr_number"],
            "issue_title": i["issue_title"],
            "issue_body": i["issue_body"],
            "ground_truth_files": i["ground_truth_files"],
            "issue_url": i.get("issue_url", ""),
            "pr_url": i.get("pr_url", ""),
        }
        for i in issues
    ]


@app.get("/eval-summary")
def eval_summary(repo: str = TARGET_REPO) -> dict[str, Any]:
    paths = get_repo_paths(repo)
    retrieval_eval = _read_json_if_exists(paths.retrieval_eval_path)
    triage_eval = _read_json_if_exists(paths.triage_eval_path)
    return {
        "repo": repo,
        "retrieval": retrieval_eval.get("summary", []) if isinstance(retrieval_eval, dict) else [],
        "triage": triage_eval.get("summary", []) if isinstance(triage_eval, dict) else [],
    }


@app.post("/triage", response_model=TriageResponse)
def triage_bug(req: TriageRequest) -> TriageResponse:
    paths = get_repo_paths(req.repo)
    query = req.query.strip()
    gt_files: list[str] | None = None

    if req.issue_number is not None:
        issues = _load_eval_issues(req.repo)
        match = next((i for i in issues if i["issue_number"] == req.issue_number), None)
        if match is None:
            raise HTTPException(
                status_code=404,
                detail=f"Issue #{req.issue_number} not found for {req.repo}",
            )
        if not query:
            query = f"{match['issue_title']}\n\n{match['issue_body']}"
        gt_files = match["ground_truth_files"]

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Provide either a non-empty `query` or a valid `issue_number`.",
        )

    retrieval_ms = 0.0
    chunks = []
    if req.use_rag:
        try:
            t0 = time.perf_counter()
            chunks = get_retriever(req.repo).retrieve(query=query, mode=req.mode, top_k=req.top_k)
            retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        llm_res = generate_triage(
            query=query,
            chunks=chunks,
            use_rag=req.use_rag,
            provider=req.provider,
            repo_slug=req.repo,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    report = llm_res["report"]
    citation_audit = None
    if req.verify and paths.repo_dir.exists():
        citation_audit = verify_citations(report, repo_root=paths.repo_dir)

    pred_score = None
    if gt_files is not None:
        pred_score = score_prediction(report.get("suspected_files", []), gt_files)

    return TriageResponse(
        repo=req.repo,
        issue_number=req.issue_number,
        mode=req.mode,
        use_rag=req.use_rag,
        provider=llm_res["provider"],
        model=llm_res["model"],
        cached=llm_res["cached"],
        retrieval_ms=retrieval_ms,
        llm_latency_ms=llm_res["latency_ms"],
        total_tokens=llm_res["tokens"].get("total_tokens", 0),
        report=report,
        retrieved_chunks=llm_res["retrieved_chunks"],
        citation_audit=citation_audit,
        ground_truth_files=gt_files,
        prediction_score=pred_score,
    )
