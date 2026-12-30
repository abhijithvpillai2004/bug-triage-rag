"""Unit tests for FastAPI backend endpoints (mocked retrieval/LLM, zero API calls)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api import app
from src.retrieval import RetrievedChunk

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "provider" in data
    assert "model" in data
    # Never expose API keys via /health
    assert "GROQ_API_KEY" not in str(data)
    assert "gsk_" not in str(data)


def test_eval_summary_endpoint() -> None:
    resp = client.get("/eval-summary")
    assert resp.status_code == 200
    data = resp.json()
    assert "retrieval" in data
    assert "triage" in data


def test_triage_requires_query_or_issue_number() -> None:
    resp = client.post("/triage", json={"query": "   "})
    assert resp.status_code == 400


def test_triage_endpoint_with_mocked_pipeline() -> None:
    fake_chunk = RetrievedChunk(
        chunk_id="ast::src/flask/app.py::Flask:1",
        file_path="src/flask/app.py",
        symbol_name="Flask",
        symbol_type="class_header",
        start_line=1,
        end_line=10,
        text="class Flask: pass",
        score=0.91,
        rank=1,
    )
    fake_llm_result = {
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "use_rag": True,
        "latency_ms": 120.5,
        "tokens": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        "cached": True,
        "retrieved_chunks": [
            {
                "chunk_id": fake_chunk.chunk_id,
                "file_path": fake_chunk.file_path,
                "symbol_name": fake_chunk.symbol_name,
                "start_line": 1,
                "end_line": 10,
                "score": 0.91,
            }
        ],
        "report": {
            "suspected_files": ["src/flask/app.py"],
            "root_cause_hypothesis": "Sample hypothesis.",
            "suggested_fix_direction": "Sample fix.",
            "confidence": "high",
            "citations": [],
        },
    }

    with (
        patch("src.api.get_retriever") as mock_ret,
        patch("src.api.generate_triage", return_value=fake_llm_result),
    ):
        mock_ret.return_value.retrieve.return_value = [fake_chunk]
        resp = client.post(
            "/triage",
            json={"query": "Crash in Flask app", "mode": "ast_dense", "top_k": 5, "verify": False},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["cached"] is True
    assert body["report"]["suspected_files"] == ["src/flask/app.py"]
    assert body["total_tokens"] == 150
