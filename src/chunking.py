"""Day 2: Compare Naive Fixed-Size Chunking vs. AST-Aware Code Chunking.

Produces two JSONL files with identical schemas so retrieval evaluation
can compare them cleanly apples-to-apples:
  - data/chunks_fixed.jsonl  (Baseline A)
  - data/chunks_ast.jsonl    (Strategy B)

Example:
    python -m src.chunking --repo-dir data/repos/flask --subdir src
"""

from __future__ import annotations

import argparse
import ast
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from src.config import (
    CHUNKS_AST_PATH,
    CHUNKS_FIXED_PATH,
    DEFAULT_SOURCE_SUBDIR,
    REPO_CLONE_DIR,
    TARGET_REPO,
    get_repo_paths,
)


@dataclass
class CodeChunk:
    chunk_id: str
    strategy: str
    file_path: str
    symbol_name: str
    symbol_type: str  # "fixed", "function", "method", "class_header", "module_fallback"
    start_line: int
    end_line: int
    text: str


def _iter_python_files(scan_dir: Path) -> list[Path]:
    return sorted(
        p for p in scan_dir.rglob("*.py")
        if "__pycache__" not in p.parts and not p.name.startswith(".")
    )


def fixed_size_chunk_file(
    file_path: Path,
    repo_root: Path,
    chunk_chars: int = 1200,
    overlap_chars: int = 200,
) -> list[CodeChunk]:
    """Naive sliding-window character chunker (ignores function/class boundaries)."""
    rel_path = file_path.relative_to(repo_root).as_posix()
    source = file_path.read_text(encoding="utf-8", errors="replace")
    if not source.strip():
        return []

    chunks: list[CodeChunk] = []
    step = max(1, chunk_chars - overlap_chars)
    idx = 0
    chunk_num = 0

    while idx < len(source):
        end_idx = min(len(source), idx + chunk_chars)
        snippet = source[idx:end_idx]
        start_line = source.count("\n", 0, idx) + 1
        end_line = source.count("\n", 0, end_idx) + 1
        chunks.append(
            CodeChunk(
                chunk_id=f"fixed::{rel_path}::{chunk_num}",
                strategy="fixed",
                file_path=rel_path,
                symbol_name=f"window_{chunk_num}",
                symbol_type="fixed",
                start_line=start_line,
                end_line=end_line,
                text=f"File: {rel_path} (lines {start_line}-{end_line})\n{snippet}",
            )
        )
        chunk_num += 1
        if end_idx >= len(source):
            break
        idx += step

    return chunks


def _segment_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """1-indexed inclusive line slice."""
    return "".join(lines[start_line - 1 : end_line])


def _node_start_with_decorators(node: ast.AST) -> int:
    start = getattr(node, "lineno", 1)
    decorators = getattr(node, "decorator_list", [])
    if decorators:
        start = min(start, min(d.lineno for d in decorators))
    return start


def ast_chunk_file(file_path: Path, repo_root: Path) -> list[CodeChunk]:
    """AST-aware chunker extracting functions, class headers, and methods with context."""
    rel_path = file_path.relative_to(repo_root).as_posix()
    source = file_path.read_text(encoding="utf-8", errors="replace")
    if not source.strip():
        return []

    lines = source.splitlines(keepends=True)
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return [
            CodeChunk(
                chunk_id=f"ast::{rel_path}::fallback",
                strategy="ast",
                file_path=rel_path,
                symbol_name="<module>",
                symbol_type="module_fallback",
                start_line=1,
                end_line=len(lines),
                text=f"File: {rel_path}\n{source[:4000]}",
            )
        ]

    chunks: list[CodeChunk] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = _node_start_with_decorators(node)
            end = node.end_lineno or start
            body = _segment_lines(lines, start, end)
            doc = ast.get_docstring(node) or ""
            header = f"File: {rel_path}\nFunction: {node.name} (lines {start}-{end})\n"
            if doc:
                header += f"Summary: {doc.splitlines()[0]}\n"
            chunks.append(
                CodeChunk(
                    chunk_id=f"ast::{rel_path}::{node.name}:{start}",
                    strategy="ast",
                    file_path=rel_path,
                    symbol_name=node.name,
                    symbol_type="function",
                    start_line=start,
                    end_line=end,
                    text=f"{header}{body}",
                )
            )

        elif isinstance(node, ast.ClassDef):
            class_start = _node_start_with_decorators(node)
            class_end = node.end_lineno or class_start
            class_doc = ast.get_docstring(node) or ""
            methods = [
                child for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            # Compact class overview chunk (signature + docstring + method list)
            method_names = ", ".join(m.name for m in methods) if methods else "none"
            class_sig_line = lines[node.lineno - 1].strip()
            overview_text = (
                f"File: {rel_path}\n"
                f"Class: {node.name} (lines {class_start}-{class_end})\n"
                f"Signature: {class_sig_line}\n"
                f"Methods: {method_names}\n"
            )
            if class_doc:
                overview_text += f"Docstring:\n{class_doc[:800]}\n"

            chunks.append(
                CodeChunk(
                    chunk_id=f"ast::{rel_path}::{node.name}:header",
                    strategy="ast",
                    file_path=rel_path,
                    symbol_name=node.name,
                    symbol_type="class_header",
                    start_line=class_start,
                    end_line=min(class_end, node.lineno + 15),
                    text=overview_text,
                )
            )

            # One chunk per method, carrying class name as context
            for method in methods:
                m_start = _node_start_with_decorators(method)
                m_end = method.end_lineno or m_start
                m_body = _segment_lines(lines, m_start, m_end)
                m_doc = ast.get_docstring(method) or ""
                qual_name = f"{node.name}.{method.name}"
                header = f"File: {rel_path}\nMethod: {qual_name} (lines {m_start}-{m_end})\n"
                if m_doc:
                    header += f"Summary: {m_doc.splitlines()[0]}\n"
                chunks.append(
                    CodeChunk(
                        chunk_id=f"ast::{rel_path}::{qual_name}:{m_start}",
                        strategy="ast",
                        file_path=rel_path,
                        symbol_name=qual_name,
                        symbol_type="method",
                        start_line=m_start,
                        end_line=m_end,
                        text=f"{header}{m_body}",
                    )
                )

    # Small module fallback (e.g., __init__.py or constants-only files)
    if not chunks:
        chunks.append(
            CodeChunk(
                chunk_id=f"ast::{rel_path}::module",
                strategy="ast",
                file_path=rel_path,
                symbol_name="<module>",
                symbol_type="module_fallback",
                start_line=1,
                end_line=len(lines),
                text=f"File: {rel_path} (lines 1-{len(lines)})\n{source[:4000]}",
            )
        )

    return chunks


def _write_jsonl(path: Path, chunks: list[CodeChunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def _print_stats(label: str, chunks: list[CodeChunk], num_files: int) -> None:
    lengths = [len(c.text) for c in chunks]
    avg_len = round(statistics.mean(lengths)) if lengths else 0
    med_len = round(statistics.median(lengths)) if lengths else 0
    max_len = max(lengths) if lengths else 0
    print(
        f"  [{label}] {num_files} files -> {len(chunks)} chunks | "
        f"avg={avg_len} chars, median={med_len} chars, max={max_len} chars"
    )


def build_chunks(
    repo_root: Path,
    subdir: str = DEFAULT_SOURCE_SUBDIR,
    out_fixed: Path = CHUNKS_FIXED_PATH,
    out_ast: Path = CHUNKS_AST_PATH,
) -> tuple[list[CodeChunk], list[CodeChunk]]:
    scan_dir = repo_root / subdir if subdir and (repo_root / subdir).exists() else repo_root
    py_files = _iter_python_files(scan_dir)
    if not py_files:
        raise FileNotFoundError(f"No .py files found in {scan_dir}")

    fixed_chunks: list[CodeChunk] = []
    ast_chunks: list[CodeChunk] = []

    for fp in py_files:
        fixed_chunks.extend(fixed_size_chunk_file(fp, repo_root))
        ast_chunks.extend(ast_chunk_file(fp, repo_root))

    _write_jsonl(out_fixed, fixed_chunks)
    _write_jsonl(out_ast, ast_chunks)

    print(f"\nChunked {scan_dir}:")
    _print_stats("fixed", fixed_chunks, len(py_files))
    _print_stats("ast  ", ast_chunks, len(py_files))
    print(f"Saved:\n  - {out_fixed}\n  - {out_ast}")
    return fixed_chunks, ast_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fixed-size and AST-aware code chunks.")
    parser.add_argument("--repo", default=TARGET_REPO, help="GitHub repo slug (e.g. pallets/flask, tox-dev/tox)")
    parser.add_argument("--repo-dir", type=Path, default=None, help="Path to local cloned repo")
    parser.add_argument("--subdir", default=DEFAULT_SOURCE_SUBDIR, help="Subdirectory to scan (e.g. src)")
    parser.add_argument("--out-fixed", type=Path, default=None)
    parser.add_argument("--out-ast", type=Path, default=None)
    args = parser.parse_args()

    paths = get_repo_paths(args.repo)
    resolved_repo_dir = args.repo_dir or paths.repo_dir
    out_fixed = args.out_fixed or paths.chunks_fixed_path
    out_ast = args.out_ast or paths.chunks_ast_path
    build_chunks(resolved_repo_dir, args.subdir, out_fixed, out_ast)

    # Record external local repo path so citation auditing & Streamlit auto-discover it
    if args.repo_dir is not None and paths.repo_name != "flask":
        meta_path = paths.data_dir / "repo_meta.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(
                {
                    "repo_slug": args.repo,
                    "repo_dir": str(resolved_repo_dir.resolve()),
                    "subdir": args.subdir,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
