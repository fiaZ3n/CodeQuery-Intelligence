"""API validation, error handling, and database tests for FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.database import DatabaseError, SQLiteRepository
from backend.main import AppState, create_app
from backend.services import (
    ClassificationService,
    CodeAlgorithmService,
    DuplicateDetectionService,
    MultiLabelTagService,
)


def make_test_client(tmp_path: Path) -> TestClient:
    state = AppState()
    state.repo = SQLiteRepository(tmp_path / "test.db")
    state.classifier = ClassificationService(tmp_path / "artifacts")
    state.retriever = DuplicateDetectionService(tmp_path / "artifacts")
    state.tag_classifier = MultiLabelTagService(tmp_path / "artifacts")
    state.code_classifier = CodeAlgorithmService(tmp_path / "artifacts")
    state.frontend_dist_dir = tmp_path / "no_dist"
    state.startup()
    app = create_app(state=state)
    return TestClient(app)


def test_health_and_metrics_when_untrained(tmp_path: Path) -> None:
    client = make_test_client(tmp_path)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "degraded"
    assert body["database_connected"] is True
    assert body["classification_model_loaded"] is False
    assert body["retrieval_index_loaded"] is False
    assert body["indexed_question_count"] == 0

    metrics = client.get("/api/v1/metrics")
    assert metrics.status_code == 200
    m = metrics.json()
    assert m["overview"]["indexed_questions"] == 0
    assert all(exp["status"] == "not_evaluated" for exp in m["classification_experiments"])
    assert all(exp["status"] == "not_evaluated" for exp in m["duplicate_experiments"])

    ds = client.get("/api/v1/datasets/status")
    assert ds.status_code == 200
    assert ds.json()["preprocessing_status"] == "not_started"


def test_analyze_returns_503_when_models_missing(tmp_path: Path) -> None:
    client = make_test_client(tmp_path)
    resp = client.post(
        "/api/v1/analyze",
        json={
            "title": "Why does vector<int> crash with segfault?",
            "description": "Erasing elements inside a loop causes segmentation fault in C++.",
            "programming_language": "C++",
            "tags": ["c++", "vector"],
        },
    )
    assert resp.status_code == 503
    assert "unavailable" in resp.json()["detail"].lower()


def test_analyze_input_validation_errors(tmp_path: Path) -> None:
    client = make_test_client(tmp_path)

    # Missing required field
    r1 = client.post("/api/v1/analyze", json={"title": "Only title provided"})
    assert r1.status_code == 422

    # Empty / too short fields
    r2 = client.post("/api/v1/analyze", json={"title": "ab", "description": "short"})
    assert r2.status_code == 422

    # Oversized input
    r3 = client.post(
        "/api/v1/analyze",
        json={"title": "x" * 305, "description": "y" * 10050},
    )
    assert r3.status_code == 422


def test_questions_and_feedback_not_found_and_db_error(tmp_path: Path, monkeypatch) -> None:
    state = AppState()
    state.repo = SQLiteRepository(tmp_path / "test.db")
    state.classifier = ClassificationService(tmp_path / "artifacts")
    state.retriever = DuplicateDetectionService(tmp_path / "artifacts")
    state.tag_classifier = MultiLabelTagService(tmp_path / "artifacts")
    state.code_classifier = CodeAlgorithmService(tmp_path / "artifacts")
    state.frontend_dist_dir = tmp_path / "no_dist"
    state.startup()
    client = TestClient(create_app(state=state))

    q_list = client.get("/api/v1/questions")
    assert q_list.status_code == 200
    assert q_list.json()["total"] == 0

    q_missing = client.get("/api/v1/questions/999999")
    assert q_missing.status_code == 404

    q_invalid = client.get("/api/v1/questions/0")
    assert q_invalid.status_code == 422

    fb_missing = client.post(
        "/api/v1/feedback",
        json={"analysis_id": 999, "rating": "helpful"},
    )
    assert fb_missing.status_code == 404

    # Simulate database error
    def raise_db_error(*_args, **_kwargs):
        raise DatabaseError("Simulated SQLite read failure")

    monkeypatch.setattr(state.repo, "get_questions", raise_db_error)
    db_err_resp = client.get("/api/v1/questions")
    assert db_err_resp.status_code == 503
    assert "Database error" in db_err_resp.json()["detail"]
