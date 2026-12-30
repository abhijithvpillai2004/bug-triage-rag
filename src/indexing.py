"""Day 3: Build local FAISS dense indexes and BM25 sparse indexes for both chunk strategies.

Model downloads are cached inside D:/bug-triage-rag/data/cache/ via src.config.

Example:
    python -m src.indexing
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    CHUNKS_AST_PATH,
    CHUNKS_FIXED_PATH,
    EMBEDDING_MODEL,
    INDEX_DIR,
    TARGET_REPO,
    get_repo_paths,
)

# Code-aware tokenizer: splits camelCase, snake_case, dots, slashes, and punctuation
_IDENT_SPLIT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def tokenize_code(text: str) -> list[str]:
    """Tokenize code/bug reports cleanly for BM25 (handles snake_case and camelCase)."""
    tokens: list[str] = []
    for raw in _IDENT_SPLIT_RE.findall(text):
        tokens.append(raw.lower())
        parts = raw.split("_") if "_" in raw else [raw]
        for part in parts:
            if not part:
                continue
            if "_" in raw:
                tokens.append(part.lower())
            camel_parts = _CAMEL_RE.sub(r"\1 \2", part).split()
            if len(camel_parts) > 1:
                for cp in camel_parts:
                    tokens.append(cp.lower())
    return tokens


def load_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}. Run `python -m src.chunking` first.")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_index_for_strategy(
    strategy: str,
    chunks_path: Path,
    embedder: Any,
    index_root: Path = INDEX_DIR,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Build and persist FAISS index, BM25 index, and chunk metadata for one strategy."""
    import faiss
    from rank_bm25 import BM25Okapi

    t0 = time.perf_counter()
    chunks = load_chunks(chunks_path)
    texts = [c["text"] for c in chunks]

    out_dir = index_root / strategy
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dense embeddings (L2-normalized -> inner product == cosine similarity)
    print(f"\n[{strategy}] Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    embeddings = embedder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)
    faiss.write_index(faiss_index, str(out_dir / "faiss.index"))

    # 2. Sparse BM25 index
    print(f"[{strategy}] Building BM25 index...")
    tokenized_corpus = [tokenize_code(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with (out_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)

    # 3. Chunk metadata
    (out_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "strategy": strategy,
        "num_chunks": len(chunks),
        "embedding_dim": int(dim),
        "embedding_model": EMBEDDING_MODEL,
        "build_seconds": elapsed,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{strategy}] Done in {elapsed}s -> {out_dir}")
    return meta


def build_all_indexes(
    index_root: Path = INDEX_DIR,
    chunks_fixed_path: Path = CHUNKS_FIXED_PATH,
    chunks_ast_path: Path = CHUNKS_AST_PATH,
) -> None:
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    build_index_for_strategy("fixed", chunks_fixed_path, embedder, index_root=index_root)
    build_index_for_strategy("ast", chunks_ast_path, embedder, index_root=index_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS + BM25 indexes for fixed and AST chunks.")
    parser.add_argument("--repo", default=TARGET_REPO, help="GitHub repo slug (e.g. pallets/flask, tox-dev/tox)")
    parser.add_argument("--index-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = get_repo_paths(args.repo)
    build_all_indexes(
        index_root=args.index_dir or paths.index_dir,
        chunks_fixed_path=paths.chunks_fixed_path,
        chunks_ast_path=paths.chunks_ast_path,
    )


if __name__ == "__main__":
    main()
