"""Day 1: Collect closed GitHub bug issues paired with their real fix PR files.

Uses the public GitHub REST API (read-only). Works without a token up to 60 req/hr,
or with an optional free GITHUB_TOKEN in .env for 5,000 req/hr.

Example:
    python -m src.collect_eval_data --repo pallets/flask --target-count 60
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

from src.config import (
    EVAL_DATASET_PATH,
    GITHUB_TOKEN,
    REPO_CLONE_DIR,
    TARGET_REPO,
    get_repo_paths,
)

LINKED_ISSUE_RE = re.compile(
    r"\b(?:fix(?:e[sd])?|close[sd]?|resolve[sd]?)\s+(?:https?://github\.com/[\w.-]+/[\w.-]+/issues/|#)(\d+)\b",
    re.IGNORECASE,
)

EXCLUDED_PATH_PARTS = (
    "tests/",
    "test/",
    "docs/",
    "doc/",
    "examples/",
    "example/",
    "scripts/",
    "benchmarks/",
)


def _resolve_token_in_memory() -> str:
    """Use GITHUB_TOKEN from env if present, otherwise read `gh auth token` in memory."""
    if GITHUB_TOKEN:
        return GITHUB_TOKEN
    if shutil.which("gh"):
        try:
            result = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except OSError:
            pass
    return ""


_RUNTIME_TOKEN: str = ""


def _headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "bug-triage-rag-eval-collector",
    }
    if _RUNTIME_TOKEN:
        headers["Authorization"] = f"Bearer {_RUNTIME_TOKEN}"
    return headers


def _get_json(url: str, params: dict[str, Any] | None = None) -> tuple[Any | None, int]:
    """Perform a GET request with simple rate-limit awareness."""
    resp = requests.get(url, headers=_headers(), params=params, timeout=20)
    remaining = int(resp.headers.get("X-RateLimit-Remaining", "10"))

    if resp.status_code == 403 and remaining == 0:
        reset_ts = int(resp.headers.get("X-RateLimit-Reset", "0"))
        wait_mins = max(1, round((reset_ts - time.time()) / 60))
        print(
            f"\n[RATE LIMIT] GitHub API limit reached (resets in ~{wait_mins} min).\n"
            "Tip: Progress is saved! Add a free read-only GITHUB_TOKEN to .env "
            "for 5,000 req/hr and re-run to resume."
        )
        return None, 0

    if resp.status_code == 404:
        return None, remaining

    resp.raise_for_status()
    return resp.json(), remaining


def _is_valid_source_py(filename: str, repo_dir: Path | None) -> bool:
    norm = filename.replace("\\", "/")
    if not norm.endswith(".py"):
        return False
    if any(norm.startswith(prefix) or f"/{prefix}" in norm for prefix in EXCLUDED_PATH_PARTS):
        return False
    if Path(norm).name in {"setup.py", "conftest.py"}:
        return False
    if repo_dir is not None and repo_dir.exists():
        if not (repo_dir / norm).exists():
            return False
    return True


def _load_existing(output_path: Path) -> list[dict[str, Any]]:
    if not output_path.exists():
        return []
    try:
        return json.loads(output_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _save(output_path: Path, records: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def collect_eval_issues(
    repo: str,
    target_count: int,
    max_pages: int,
    min_files: int,
    max_files: int,
    output_path: Path,
    repo_dir: Path | None,
) -> list[dict[str, Any]]:
    """Collect merged PRs that fix a single linked GitHub issue modifying 1-3 source files."""
    records = _load_existing(output_path)
    seen_prs = {r["pr_number"] for r in records}
    seen_issues = {r["issue_number"] for r in records}

    if records:
        print(f"Resuming with {len(records)} already-collected examples from {output_path}")

    global _RUNTIME_TOKEN
    _RUNTIME_TOKEN = _resolve_token_in_memory()

    if _RUNTIME_TOKEN:
        source = "GITHUB_TOKEN env" if GITHUB_TOKEN else "gh CLI (in-memory)"
        print(f"[INFO] Authenticated via {source} (5,000 req/hr limit).")
    else:
        print(
            "[INFO] No GitHub token found — using unauthenticated limit (60 req/hr).\n"
            "       You can collect ~15-20 examples now, or authenticate via `gh auth login`."
        )

    base_url = f"https://api.github.com/repos/{repo}"

    for page in range(1, max_pages + 1):
        if len(records) >= target_count:
            break

        print(f"\nScanning closed PRs page {page}/{max_pages} for {repo}...")
        pulls, remaining = _get_json(
            f"{base_url}/pulls",
            params={"state": "closed", "sort": "updated", "direction": "desc", "per_page": 100, "page": page},
        )
        if pulls is None:
            break
        if not pulls:
            print("No more PRs returned.")
            break

        for pr in pulls:
            if len(records) >= target_count:
                break

            pr_num = pr.get("number")
            if pr_num in seen_prs or not pr.get("merged_at"):
                continue

            body = pr.get("body") or ""
            match = LINKED_ISSUE_RE.search(body)
            if not match:
                continue

            issue_num = int(match.group(1))
            if issue_num in seen_issues:
                continue

            # Fetch PR modified files
            files_data, remaining = _get_json(f"{base_url}/pulls/{pr_num}/files", params={"per_page": 100})
            if files_data is None:
                if remaining == 0:
                    _save(output_path, records)
                    return records
                continue

            changed_source_files = sorted(
                {
                    f["filename"].replace("\\", "/")
                    for f in files_data
                    if f.get("status") != "added" and _is_valid_source_py(f.get("filename", ""), repo_dir)
                }
            )

            if not (min_files <= len(changed_source_files) <= max_files):
                continue

            # Fetch the linked issue description (this becomes the bug report query!)
            issue_data, remaining = _get_json(f"{base_url}/issues/{issue_num}")
            if issue_data is None:
                if remaining == 0:
                    _save(output_path, records)
                    return records
                continue

            # Skip if the linked number is actually another PR
            if "pull_request" in issue_data:
                continue

            issue_title = (issue_data.get("title") or "").strip()
            issue_body = (issue_data.get("body") or "").strip()
            if not issue_title or len(issue_body) < 30:
                continue

            record = {
                "issue_number": issue_num,
                "pr_number": pr_num,
                "issue_title": issue_title,
                "issue_body": issue_body[:3000],  # cap very long tracebacks
                "issue_url": issue_data.get("html_url", ""),
                "pr_url": pr.get("html_url", ""),
                "pr_title": (pr.get("title") or "").strip(),
                "merged_at": pr.get("merged_at"),
                "labels": [lbl["name"] for lbl in issue_data.get("labels", []) if "name" in lbl],
                "ground_truth_files": changed_source_files,
            }
            records.append(record)
            seen_prs.add(pr_num)
            seen_issues.add(issue_num)
            _save(output_path, records)
            print(
                f"  [{len(records):03d}/{target_count}] Issue #{issue_num} -> PR #{pr_num} "
                f"| files={changed_source_files} (api_left={remaining})"
            )

    _save(output_path, records)
    print(f"\nDone! Saved {len(records)} eval pairs to {output_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect GitHub issue -> fix PR evaluation dataset.")
    parser.add_argument("--repo", default=TARGET_REPO, help="GitHub repo as owner/name (default: pallets/flask)")
    parser.add_argument("--target-count", type=int, default=60, help="Target number of issue-PR pairs")
    parser.add_argument("--max-pages", type=int, default=10, help="Max PR pages (100 PRs/page) to scan")
    parser.add_argument("--min-files", type=int, default=1, help="Min modified source .py files")
    parser.add_argument("--max-files", type=int, default=3, help="Max modified source .py files")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path")
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=None,
        help="Local clone path to verify ground-truth files still exist (ignored if missing)",
    )
    args = parser.parse_args()

    paths = get_repo_paths(args.repo)
    output_path = args.output or paths.eval_path
    resolved_repo_dir = args.repo_dir or paths.repo_dir
    repo_dir = resolved_repo_dir if resolved_repo_dir.exists() else None
    if repo_dir:
        print(f"Filtering ground-truth files against local repo snapshot: {repo_dir}")
    else:
        print(
            f"[NOTE] Local repo clone not found at {resolved_repo_dir}; "
            "skipping local file existence check."
        )

    try:
        collect_eval_issues(
            repo=args.repo,
            target_count=args.target_count,
            max_pages=args.max_pages,
            min_files=args.min_files,
            max_files=args.max_files,
            output_path=output_path,
            repo_dir=repo_dir,
        )
    except requests.RequestException as exc:
        print(f"[ERROR] GitHub API request failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
