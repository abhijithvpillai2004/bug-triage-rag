"""Unit tests for triage JSON parsing, schema validation, and citation verification."""

from pathlib import Path

from src.eval_triage import score_prediction, verify_citations
from src.triage import TriageReport, _extract_json_object


def test_extract_json_object_strips_markdown_fences() -> None:
    raw = '```json\n{"suspected_files": ["src/a.py"], "root_cause_hypothesis": "x", "suggested_fix_direction": "y", "confidence": "high", "citations": []}\n```'
    parsed = _extract_json_object(raw)
    report = TriageReport.model_validate(parsed)
    assert report.suspected_files == ["src/a.py"]
    assert report.confidence == "high"


def test_verify_citations_detects_real_and_hallucinated_quotes(tmp_path: Path) -> None:
    src = tmp_path / "src" / "flask"
    src.mkdir(parents=True)
    (src / "sample.py").write_text(
        "def greet(name):\n    if not name:\n        raise ValueError('empty')\n    return f'hi {name}'\n",
        encoding="utf-8",
    )

    report = {
        "suspected_files": ["src/flask/sample.py", "src/flask/does_not_exist.py"],
        "citations": [
            {
                "file_path": "src/flask/sample.py",
                "symbol_name": "greet",
                "start_line": 2,
                "end_line": 3,
                "quote": "if not name:\n    raise ValueError('empty')",
            },
            {
                "file_path": "src/flask/sample.py",
                "symbol_name": "greet",
                "start_line": 1,
                "end_line": 2,
                "quote": "raise RuntimeError('hallucinated line')",
            },
        ],
    }

    res = verify_citations(report, repo_root=tmp_path)
    assert res["suspected_exist_rate"] == 0.5
    assert res["n_citations"] == 2
    assert res["verified_quotes"] == 1
    assert res["verified_line_quotes"] == 1
    assert res["quote_grounded_rate"] == 0.5


def test_score_prediction_metrics() -> None:
    scores = score_prediction(
        ["src/flask/wrong.py", "src/flask/app.py"],
        ["src/flask/app.py", "src/flask/helpers.py"],
    )
    assert scores["hit1"] == 0.0
    assert scores["hit3"] == 1.0
    assert scores["recall3"] == 0.5


def test_filter_empty_string_citations() -> None:
    from src.triage import _extract_json_object

    raw = '{"suspected_files": ["src/a.py"], "root_cause_hypothesis": "x", "suggested_fix_direction": "y", "confidence": "low", "citations": ["", {"file_path": "src/a.py", "start_line": 1, "end_line": 2, "quote": "pass"}]}'
    parsed = _extract_json_object(raw)
    parsed["citations"] = [c for c in parsed["citations"] if isinstance(c, dict)]
    report = TriageReport.model_validate(parsed)
    assert len(report.citations) == 1


def test_wilson_ci_95_and_repo_paths() -> None:
    from src.config import get_repo_paths
    from src.eval_triage import wilson_ci_95

    lo, hi = wilson_ci_95(34, 45)
    assert 60.0 < lo < 75.6 < hi < 88.0

    flask_p = get_repo_paths("pallets/flask")
    tox_p = get_repo_paths("tox-dev/tox")
    assert flask_p.eval_path.name == "eval_issues.json"
    assert "projects" in str(tox_p.eval_path)
