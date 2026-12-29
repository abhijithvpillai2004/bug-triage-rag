"""Day 4: Dense, Sparse (BM25), Hybrid (RRF), and Cross-Encoder Reranking retrieval.

Supports four comparable strategies:
  - fixed_dense       : Fixed-size chunks + FAISS cosine search
  - ast_dense         : AST chunks + FAISS cosine search
  - ast_hybrid        : AST chunks + BM25 + FAISS fused with Reciprocal Rank Fusion (RRF)
  - ast_hybrid_rerank : AST Hybrid top-N reranked with a local Cross-Encoder
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import EMBEDDING_MODEL, INDEX_DIR, RERANKER_MODEL
from src.indexing import tokenize_code

# BGE models perform best with this query instruction prefix
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class RetrievedChunk:
    chunk_id: str
    file_path: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    text: str
    score: float
    rank: int


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked lists of document indices via RRF: sum(1 / (k + rank))."""
    scores: dict[int, float] = {}
    for ranked_list in rankings:
        for rank, doc_idx in enumerate(ranked_list, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def rank_unique_files(results: list[RetrievedChunk]) -> list[str]:
    """Deduplicate retrieved chunks to an ordered list of unique file paths (best rank wins)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for r in results:
        if r.file_path not in seen:
            seen.add(r.file_path)
            ordered.append(r.file_path)
    return ordered


class StrategyIndex:
    """Loaded FAISS + BM25 + metadata bundle for one chunking strategy."""

    def __init__(self, index_dir: Path) -> None:
        import faiss

        self.index_dir = index_dir
        self.faiss_index = faiss.read_index(str(index_dir / "faiss.index"))
        with (index_dir / "bm25.pkl").open("rb") as f:
            self.bm25 = pickle.load(f)
        self.chunks: list[dict[str, Any]] = json.loads(
            (index_dir / "chunks.json").read_text(encoding="utf-8")
        )

    def dense_search(self, query_embedding: np.ndarray, top_k: int) -> tuple[list[int], list[float]]:
        scores, indices = self.faiss_index.search(query_embedding, min(top_k, len(self.chunks)))
        valid_ids: list[int] = []
        valid_scores: list[float] = []
        for idx, sc in zip(indices[0], scores[0]):
            if idx >= 0:
                valid_ids.append(int(idx))
                valid_scores.append(float(sc))
        return valid_ids, valid_scores

    def bm25_search(self, query: str, top_k: int) -> list[int]:
        tokens = tokenize_code(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top_n = min(top_k, len(scores))
        top_idx = np.argpartition(scores, -top_n)[-top_n:]
        ordered = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [int(i) for i in ordered]

    def to_retrieved(self, indices_and_scores: list[tuple[int, float]]) -> list[RetrievedChunk]:
        out: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(indices_and_scores, start=1):
            c = self.chunks[idx]
            out.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    file_path=c["file_path"],
                    symbol_name=c["symbol_name"],
                    symbol_type=c["symbol_type"],
                    start_line=c["start_line"],
                    end_line=c["end_line"],
                    text=c["text"],
                    score=float(score),
                    rank=rank,
                )
            )
        return out


class CodeRetriever:
    """High-level retriever supporting all ablation strategies with lazy model loading."""

    def __init__(
        self,
        index_root: Path = INDEX_DIR,
        embedding_model: str = EMBEDDING_MODEL,
        reranker_model: str = RERANKER_MODEL,
    ) -> None:
        self.index_root = index_root
        self.embedding_model_name = embedding_model
        self.reranker_model_name = reranker_model
        self._embedder: Any = None
        self._reranker: Any = None
        self._indexes: dict[str, StrategyIndex] = {}

    def _get_index(self, strategy: str) -> StrategyIndex:
        if strategy not in self._indexes:
            self._indexes[strategy] = StrategyIndex(self.index_root / strategy)
        return self._indexes[strategy]

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_model_name)
        return self._reranker

    def embed_query(self, query: str) -> np.ndarray:
        text = query[:2000]
        if "bge" in self.embedding_model_name.lower():
            text = BGE_QUERY_PREFIX + text
        emb = self._get_embedder().encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        return emb

    def retrieve(
        self,
        query: str,
        mode: str = "ast_hybrid_rerank",
        top_k: int = 20,
        candidate_k: int = 30,
        rrf_k: int = 60,
        query_embedding: np.ndarray | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked code chunks using the specified mode."""
        q_emb = query_embedding if query_embedding is not None else self.embed_query(query)

        if mode == "fixed_dense":
            idx = self._get_index("fixed")
            ids, scores = idx.dense_search(q_emb, top_k)
            return idx.to_retrieved(list(zip(ids, scores)))

        if mode == "ast_dense":
            idx = self._get_index("ast")
            ids, scores = idx.dense_search(q_emb, top_k)
            return idx.to_retrieved(list(zip(ids, scores)))

        if mode == "ast_bm25":
            idx = self._get_index("ast")
            ids = idx.bm25_search(query, top_k)
            return idx.to_retrieved([(i, 1.0 / r) for r, i in enumerate(ids, start=1)])

        if mode == "ast_hybrid":
            idx = self._get_index("ast")
            dense_ids, _ = idx.dense_search(q_emb, candidate_k)
            bm25_ids = idx.bm25_search(query, candidate_k)
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=rrf_k)[:top_k]
            return idx.to_retrieved(fused)

        if mode == "ast_hybrid_rerank":
            idx = self._get_index("ast")
            dense_ids, _ = idx.dense_search(q_emb, candidate_k)
            bm25_ids = idx.bm25_search(query, candidate_k)
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=rrf_k)[:candidate_k]

            candidate_ids = [doc_id for doc_id, _ in fused]
            pairs = [(query[:1200], idx.chunks[doc_id]["text"][:1800]) for doc_id in candidate_ids]
            ce_scores = self._get_reranker().predict(pairs)
            reranked = sorted(
                zip(candidate_ids, [float(s) for s in ce_scores]),
                key=lambda item: item[1],
                reverse=True,
            )[:top_k]
            return idx.to_retrieved(reranked)

        raise ValueError(
            f"Unknown retrieval mode '{mode}'. "
            "Expected one of: fixed_dense, ast_dense, ast_bm25, ast_hybrid, ast_hybrid_rerank"
        )
