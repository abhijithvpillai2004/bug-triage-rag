"""Unit tests for RRF fusion, code tokenization, and file-level metrics."""

from src.eval_retrieval import compute_file_metrics
from src.indexing import tokenize_code
from src.retrieval import RetrievedChunk, rank_unique_files, reciprocal_rank_fusion


def test_tokenize_code_splits_snake_and_camel() -> None:
    tokens = tokenize_code("FlaskApp.handle_httpException")
    assert "flask" in tokens
    assert "app" in tokens
    assert "handle" in tokens
    assert "http" in tokens
    assert "exception" in tokens


def test_reciprocal_rank_fusion_promotes_shared_docs() -> None:
    fused = reciprocal_rank_fusion([[10, 20, 30], [20, 40, 10]], k=60)
    ranked_ids = [doc_id for doc_id, _ in fused]
    # 20 is rank 2 + rank 1; 10 is rank 1 + rank 3 -> both beat docs appearing once
    assert set(ranked_ids[:2]) == {10, 20}
    assert ranked_ids[0] == 20


def test_rank_unique_files_and_metrics() -> None:
    chunks = [
        RetrievedChunk("1", "src/a.py", "f1", "function", 1, 5, "", 0.9, 1),
        RetrievedChunk("2", "src/a.py", "f2", "function", 6, 10, "", 0.8, 2),
        RetrievedChunk("3", "src/b.py", "f3", "function", 1, 5, "", 0.7, 3),
        RetrievedChunk("4", "src/c.py", "f4", "function", 1, 5, "", 0.6, 4),
    ]
    files = rank_unique_files(chunks)
    assert files == ["src/a.py", "src/b.py", "src/c.py"]

    metrics = compute_file_metrics(files, ["src/b.py", "src/d.py"])
    assert metrics["hit1"] == 0.0
    assert metrics["hit5"] == 1.0
    assert metrics["recall5"] == 0.5
    assert metrics["mrr"] == 0.5
