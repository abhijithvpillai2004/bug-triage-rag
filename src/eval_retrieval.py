"""Evaluate retrieval strategies against real GitHub issue -> fix PR ground truth.

Zero LLM API calls required — runs 100% locally.

Example:
    python -m src.eval_retrieval
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from src.config import DATA_DIR, EVAL_DATASET_PATH, INDEX_DIR, TARGET_REPO, get_repo_paths
from src.retrieval import CodeRetriever, rank_unique_files

MODES = [
    ("fixed_dense", "Fixed-size + Dense (FAISS)"),
    ("ast_dense", "AST + Dense (FAISS)"),
    ("ast_bm25", "AST + Sparse (BM25)"),
    ("ast_hybrid", "AST + Hybrid (BM25 + FAISS + RRF)"),
    ("ast_hybrid_rerank", "AST + Hybrid + Cross-Encoder Rerank"),
]


def compute_file_metrics(ranked_files: list[str], ground_truth: list[str]) -> dict[str, float]:
    """Compute file-level Hit@1, Hit@5, Recall@5, and MRR (over top-10 unique files)."""
    gt_set = set(ground_truth)
    top1 = ranked_files[:1]
    top5 = ranked_files[:5]
    top10 = ranked_files[:10]

    hit1 = 1.0 if any(f in gt_set for f in top1) else 0.0
    hit5 = 1.0 if any(f in gt_set for f in top5) else 0.0
    recall5 = len(gt_set.intersection(top5)) / len(gt_set) if gt_set else 0.0

    mrr = 0.0
    for rank, f in enumerate(top10, start=1):
        if f in gt_set:
            mrr = 1.0 / rank
            break

    return {"hit1": hit1, "hit5": hit5, "recall5": recall5, "mrr": mrr}


def format_issue_query(issue: dict[str, Any]) -> str:
    return f"{issue['issue_title']}\n\n{issue['issue_body']}"


def evaluate_all(
    eval_path: Path = EVAL_DATASET_PATH,
    index_root: Path = INDEX_DIR,
    out_dir: Path = DATA_DIR,
    top_k_chunks: int = 25,
    candidate_k: int = 30,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = json.loads(eval_path.read_text(encoding="utf-8"))
    retriever = CodeRetriever(index_root=index_root)

    # Pre-embed queries once so embeddings are shared identically across dense/hybrid modes
    print(f"Pre-embedding {len(issues)} bug report queries...")
    queries = [format_issue_query(item) for item in issues]
    query_embs = [retriever.embed_query(q) for q in queries]

    # Warm up cross-encoder before timing
    print("Evaluating retrieval modes...")
    summary_rows: list[dict[str, Any]] = []
    detailed: dict[str, list[dict[str, Any]]] = {}

    for mode, label in MODES:
        per_issue: list[dict[str, Any]] = []
        latencies_ms: list[float] = []

        for issue, q, q_emb in zip(issues, queries, query_embs):
            t0 = time.perf_counter()
            chunks = retriever.retrieve(
                query=q,
                mode=mode,
                top_k=top_k_chunks,
                candidate_k=candidate_k,
                query_embedding=q_emb,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            ranked_files = rank_unique_files(chunks)
            metrics = compute_file_metrics(ranked_files, issue["ground_truth_files"])
            per_issue.append(
                {
                    "issue_number": issue["issue_number"],
                    "pr_number": issue["pr_number"],
                    "ground_truth_files": issue["ground_truth_files"],
                    "predicted_top5_files": ranked_files[:5],
                    "latency_ms": round(elapsed_ms, 2),
                    **metrics,
                }
            )

        detailed[mode] = per_issue
        row = {
            "mode": mode,
            "label": label,
            "n_issues": len(issues),
            "hit1": round(statistics.mean(r["hit1"] for r in per_issue) * 100, 1),
            "hit5": round(statistics.mean(r["hit5"] for r in per_issue) * 100, 1),
            "recall5": round(statistics.mean(r["recall5"] for r in per_issue) * 100, 1),
            "mrr": round(statistics.mean(r["mrr"] for r in per_issue), 3),
            "avg_latency_ms": round(statistics.mean(latencies_ms), 1),
        }
        summary_rows.append(row)
        print(
            f"  [{mode:18s}] Hit@1={row['hit1']:5.1f}% | Hit@5={row['hit5']:5.1f}% | "
            f"Recall@5={row['recall5']:5.1f}% | MRR={row['mrr']:.3f} | "
            f"avg_latency={row['avg_latency_ms']:.1f}ms"
        )

    # Save JSON + CSV outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / "retrieval_eval.json"
    summary_json.write_text(
        json.dumps({"summary": summary_rows, "details": detailed}, indent=2),
        encoding="utf-8",
    )

    summary_csv = out_dir / "retrieval_eval_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nMarkdown Table (ready for README.md):\n")
    print("| Strategy | File `Hit@1` | File `Hit@5` | File `Recall@5` | File `MRR` | Avg Latency (ms) |")
    print("| --- | :---: | :---: | :---: | :---: | :---: |")
    for r in summary_rows:
        print(
            f"| {r['label']} | {r['hit1']:.1f}% | {r['hit5']:.1f}% | "
            f"{r['recall5']:.1f}% | {r['mrr']:.3f} | {r['avg_latency_ms']:.1f} |"
        )
    print(f"\nSaved:\n  - {summary_json}\n  - {summary_csv}")
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval strategies on real GitHub bug issues.")
    parser.add_argument("--repo", default=TARGET_REPO, help="GitHub repo slug (e.g. pallets/flask, tox-dev/tox)")
    parser.add_argument("--eval-path", type=Path, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--top-k-chunks", type=int, default=25)
    parser.add_argument("--candidate-k", type=int, default=30)
    args = parser.parse_args()
    paths = get_repo_paths(args.repo)
    evaluate_all(
        eval_path=args.eval_path or paths.eval_path,
        index_root=args.index_dir or paths.index_dir,
        out_dir=args.out_dir or paths.data_dir,
        top_k_chunks=args.top_k_chunks,
        candidate_k=args.candidate_k,
    )


if __name__ == "__main__":
    main()
