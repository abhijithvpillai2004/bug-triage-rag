"""Day 7: Programmatic citation & groundedness evaluation (Zero-shot vs. AST-RAG).

Checks real LLM triage outputs against:
  1. Real GitHub fix PR ground-truth files (Hit@1, Hit@3, File Recall)
  2. Real local source files on disk (Existence %, Verbatim Quote Groundedness %, Line-Range Match %)

No LLM-as-judge calls needed — 100% deterministic verification.

Example:
    python -m src.eval_triage --limit 20
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any

from src.config import DATA_DIR, EVAL_DATASET_PATH, REPO_CLONE_DIR, TARGET_REPO, get_repo_paths
from src.retrieval import CodeRetriever
from src.triage import generate_triage


def wilson_ci_95(successes: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval (returned in percent 0-100)."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.95996
    p = successes / n
    denom = 1 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100, 1), round(min(1.0, center + half) * 100, 1))


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify_citations(
    report: dict[str, Any],
    repo_root: Path = REPO_CLONE_DIR,
    line_tolerance: int = 5,
) -> dict[str, Any]:
    """Deterministically verify suspected file existence, verbatim quotes, and line ranges."""
    suspected = report.get("suspected_files") or []
    citations = report.get("citations") or []

    existing_suspected = sum(
        1 for fp in suspected if (repo_root / fp.replace("\\", "/")).is_file()
    )
    suspected_exist_rate = existing_suspected / len(suspected) if suspected else 0.0

    verified_quotes = 0
    verified_line_quotes = 0
    citation_details: list[dict[str, Any]] = []

    for cit in citations:
        rel = str(cit.get("file_path", "")).replace("\\", "/").lstrip("/")
        full_path = repo_root / rel
        quote = str(cit.get("quote", ""))
        norm_quote = _normalize_ws(quote)
        start_line = int(cit.get("start_line", 1) or 1)
        end_line = int(cit.get("end_line", start_line) or start_line)

        file_exists = full_path.is_file()
        quote_in_file = False
        quote_in_range = False

        if file_exists and norm_quote and len(norm_quote) >= 6:
            source = full_path.read_text(encoding="utf-8", errors="replace")
            if norm_quote in _normalize_ws(source):
                quote_in_file = True
                lines = source.splitlines()
                lo = max(0, start_line - 1 - line_tolerance)
                hi = min(len(lines), max(start_line, end_line) + line_tolerance)
                window_text = _normalize_ws("\n".join(lines[lo:hi]))
                if norm_quote in window_text:
                    quote_in_range = True

        if quote_in_file:
            verified_quotes += 1
        if quote_in_range:
            verified_line_quotes += 1

        citation_details.append(
            {
                "file_path": rel,
                "file_exists": file_exists,
                "quote_in_file": quote_in_file,
                "quote_in_range": quote_in_range,
            }
        )

    n_cit = len(citations)
    return {
        "n_suspected": len(suspected),
        "suspected_exist_rate": suspected_exist_rate,
        "n_citations": n_cit,
        "verified_quotes": verified_quotes,
        "verified_line_quotes": verified_line_quotes,
        "quote_grounded_rate": (verified_quotes / n_cit) if n_cit else 0.0,
        "line_grounded_rate": (verified_line_quotes / n_cit) if n_cit else 0.0,
        "details": citation_details,
    }


def score_prediction(predicted_files: list[str], ground_truth_files: list[str]) -> dict[str, float]:
    norm_pred = [p.replace("\\", "/").lstrip("/") for p in predicted_files]
    gt_set = {g.replace("\\", "/").lstrip("/") for g in ground_truth_files}
    hit1 = 1.0 if norm_pred[:1] and norm_pred[0] in gt_set else 0.0
    hit3 = 1.0 if any(p in gt_set for p in norm_pred[:3]) else 0.0
    recall = len(gt_set.intersection(norm_pred[:3])) / len(gt_set) if gt_set else 0.0
    return {"hit1": hit1, "hit3": hit3, "recall3": recall}


def evaluate_triage(
    limit: int = 20,
    retrieval_mode: str = "ast_dense",
    top_k: int = 5,
    sleep_seconds: float = 1.5,
    provider: str | None = None,
    model: str | None = None,
    repo_slug: str = TARGET_REPO,
    eval_path: Path | None = None,
    repo_root: Path | None = None,
    index_root: Path | None = None,
    out_dir: Path | None = None,
) -> list[dict[str, Any]]:
    paths = get_repo_paths(repo_slug)
    eval_path = eval_path or paths.eval_path
    repo_root = repo_root or paths.repo_dir
    index_root = index_root or paths.index_dir
    out_dir = out_dir or paths.data_dir

    issues = json.loads(eval_path.read_text(encoding="utf-8"))[:limit]
    retriever = CodeRetriever(index_root=index_root)

    configs = [
        ("zero_shot_llm", "Zero-shot LLM (No RAG)", False),
        (f"rag_{retrieval_mode}", f"AST-RAG ({retrieval_mode}, top-{top_k})", True),
    ]

    summary_rows: list[dict[str, Any]] = []
    details_out: dict[str, list[dict[str, Any]]] = {}

    for key, label, use_rag in configs:
        print(f"\n=== [{repo_slug}] Evaluating: {label} on {len(issues)} real issues ===")
        rows: list[dict[str, Any]] = []

        for idx, issue in enumerate(issues, start=1):
            query = f"{issue['issue_title']}\n\n{issue['issue_body']}"
            chunks = retriever.retrieve(query=query, mode=retrieval_mode, top_k=top_k) if use_rag else []

            try:
                res = generate_triage(
                    query=query,
                    chunks=chunks,
                    use_rag=use_rag,
                    provider=provider,
                    model=model,
                    repo_slug=repo_slug,
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)
                print(f"  [SKIP] #{issue['issue_number']} failed after retries: {err_msg}")
                lower_err = err_msg.lower()
                if any(k in lower_err for k in ("requests per day", "rpd", "tokens per day", "tpd")):
                    print("  [STOP] Daily provider limit (RPD/TPD) reached — stopping loop early (progress cached).")
                    break
                continue

            report = res["report"]
            pred_metrics = score_prediction(report.get("suspected_files", []), issue["ground_truth_files"])
            cite_metrics = verify_citations(report, repo_root=repo_root)

            row = {
                "issue_number": issue["issue_number"],
                "pr_number": issue["pr_number"],
                "cached": res["cached"],
                "latency_ms": res["latency_ms"],
                "total_tokens": res["tokens"].get("total_tokens", 0),
                **pred_metrics,
                "suspected_exist_rate": cite_metrics["suspected_exist_rate"],
                "n_citations": cite_metrics["n_citations"],
                "quote_grounded_rate": cite_metrics["quote_grounded_rate"],
                "line_grounded_rate": cite_metrics["line_grounded_rate"],
            }
            rows.append(row)
            status = "cache" if res["cached"] else f"{res['latency_ms']:.0f}ms"
            print(
                f"  [{idx:02d}/{len(issues)}] #{issue['issue_number']} | "
                f"Hit@1={row['hit1']:.0f} Hit@3={row['hit3']:.0f} | "
                f"QuotesOK={row['quote_grounded_rate']*100:.0f}% ({row['n_citations']}) | {status}"
            )

            if not res["cached"] and sleep_seconds > 0 and idx < len(issues):
                time.sleep(sleep_seconds)

        details_out[key] = rows
        with_cits = [r for r in rows if r["n_citations"] > 0]
        n_rows = len(rows)
        hit1_ok = sum(1 for r in rows if r["hit1"] == 1.0)
        hit1_ci = wilson_ci_95(hit1_ok, n_rows)
        summary = {
            "repo": repo_slug,
            "config": key,
            "label": label,
            "n_issues": n_rows,
            "hit1": round((hit1_ok / n_rows) * 100, 1) if n_rows else 0.0,
            "hit1_ci95_low": hit1_ci[0],
            "hit1_ci95_high": hit1_ci[1],
            "hit3": round(statistics.mean(r["hit3"] for r in rows) * 100, 1) if n_rows else 0.0,
            "recall3": round(statistics.mean(r["recall3"] for r in rows) * 100, 1) if n_rows else 0.0,
            "file_exists_pct": round(statistics.mean(r["suspected_exist_rate"] for r in rows) * 100, 1) if n_rows else 0.0,
            "quote_grounded_pct": round(
                (statistics.mean(r["quote_grounded_rate"] for r in with_cits) * 100) if with_cits else 0.0,
                1,
            ),
            "line_grounded_pct": round(
                (statistics.mean(r["line_grounded_rate"] for r in with_cits) * 100) if with_cits else 0.0,
                1,
            ),
            "avg_tokens": round(statistics.mean(r["total_tokens"] for r in rows)) if n_rows else 0,
            "avg_latency_ms": round(statistics.mean(r["latency_ms"] for r in rows)) if n_rows else 0,
        }
        summary_rows.append(summary)

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "triage_eval.json"
    json_path.write_text(json.dumps({"summary": summary_rows, "details": details_out}, indent=2), encoding="utf-8")

    csv_path = out_dir / "triage_eval_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nMarkdown Table for {repo_slug} (ready for README.md):\n")
    print("| Pipeline | n | `Hit@1` (95% CI) | `Hit@3` | `Recall@3` | Real File % | Verified Quote % | Line-Match % | Avg Tokens | Avg Latency (ms) |")
    print("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in summary_rows:
        print(
            f"| {s['label']} | {s['n_issues']} | {s['hit1']:.1f}% [{s['hit1_ci95_low']:.1f}–{s['hit1_ci95_high']:.1f}] | "
            f"{s['hit3']:.1f}% | {s['recall3']:.1f}% | "
            f"{s['file_exists_pct']:.1f}% | {s['quote_grounded_pct']:.1f}% | {s['line_grounded_pct']:.1f}% | "
            f"{s['avg_tokens']} | {s['avg_latency_ms']} |"
        )
    print(f"\nSaved:\n  - {json_path}\n  - {csv_path}")
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Zero-shot LLM vs. AST-RAG triage & citation groundedness.")
    parser.add_argument("--repo", default=TARGET_REPO, help="GitHub repo slug (e.g. pallets/flask, tox-dev/tox)")
    parser.add_argument("--limit", type=int, default=20, help="Number of issues to evaluate (default: 20)")
    parser.add_argument("--mode", default="ast_dense", help="Retrieval mode (default: ast_dense)")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K chunks passed to LLM")
    parser.add_argument("--sleep", type=float, default=1.5, help="Seconds to pause between uncached API calls")
    parser.add_argument("--provider", default=None, help="groq or gemini")
    parser.add_argument("--model", default=None, help="Optional model override")
    args = parser.parse_args()

    evaluate_triage(
        limit=args.limit,
        retrieval_mode=args.mode,
        top_k=args.top_k,
        sleep_seconds=args.sleep,
        provider=args.provider,
        model=args.model,
        repo_slug=args.repo,
    )


if __name__ == "__main__":
    main()
