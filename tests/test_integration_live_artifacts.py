"""Integration tests verifying real saved artifacts with FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.database import SQLiteRepository
from backend.main import AppState, create_app
from backend.services import (
    ClassificationService,
    DuplicateDetectionService,
    MultiLabelTagService,
)


@pytest.mark.skipif(
    not (settings.artifacts_dir / "classification" / "active" / "classifier.joblib").is_file(),
    reason="Trained active classification artifact not present yet.",
)
def test_real_artifacts_inference_and_feedback_integration(tmp_path: Path) -> None:
    state = AppState()
    state.repo = SQLiteRepository(tmp_path / "integration.db")
    state.classifier = state.classifier.__class__(settings.artifacts_dir)
    state.retriever = state.retriever.__class__(settings.artifacts_dir)
    state.startup()

    client = TestClient(create_app(state=state))

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    h = health.json()
    assert h["status"] == "ok"
    assert h["classification_model_loaded"] is True
    assert h["retrieval_index_loaded"] is True

    analyze = client.post(
        "/api/v1/analyze",
        json={
            "title": "Why does std::vector<int> cause segmentation fault on erase?",
            "description": (
                "<p>When erasing elements from a C++ <code>vector&lt;int&gt;</code> inside a loop "
                "where <code>it != vec.end()</code>, my program crashes with a segmentation fault.</p>"
            ),
            "programming_language": "C++",
            "tags": ["c++", "vector", "segmentation-fault"],
        },
    )
    assert analyze.status_code == 200
    body = analyze.json()
    assert body["predicted_category"]
    assert body["model_name"]
    assert body["model_version"]
    assert len(body["similar_questions"]) == 5
    assert "not duplicate probability" in body["threshold_note"].lower()

    fb = client.post(
        "/api/v1/feedback",
        json={
            "analysis_id": body["analysis_id"],
            "target_question_id": body["similar_questions"][0]["question_id"],
            "rating": "helpful",
            "predicted_category_correct": True,
        },
    )
    assert fb.status_code == 200
    assert fb.json()["status"] == "saved"


@pytest.mark.skipif(
    not (settings.artifacts_dir / "code_algorithms" / "active" / "classifier.joblib").is_file(),
    reason="Trained active code_algorithms artifact not present yet.",
)
def test_real_code_only_algorithm_prediction_integration(tmp_path: Path) -> None:
    state = AppState()
    state.repo = SQLiteRepository(tmp_path / "integration_code.db")
    state.startup()

    client = TestClient(create_app(state=state))
    code_resp = client.post(
        "/api/v1/analyze-code",
        json={
            "programming_language": "Python",
            "code": (
                "import bisect\n"
                "def check(mid, a, x, k):\n"
                "    return mid * x + a > (1 << min(mid, 30))\n"
                "lo, hi = 0, 10**9\n"
                "while lo < hi:\n"
                "    mid = (lo + hi + 1) // 2\n"
                "    if check(mid, 5, 2, 1):\n"
                "        lo = mid\n"
                "    else:\n"
                "        hi = mid - 1\n"
                "print(lo)\n"
            ),
        },
    )
    assert code_resp.status_code == 200
    data = code_resp.json()
    assert data["model_name"]
    all_returned_tags = {
        t["tag"] for t in data["predicted_algorithms"] + data["candidate_algorithms"]
    }
    assert len(all_returned_tags) > 0
    assert "binary search" in all_returned_tags

    # Verify fresh deployment health & auto-seeded metrics with ONLY code_algorithms loaded
    empty_dir = tmp_path / "empty_models"
    code_only_state = AppState()
    code_only_state.repo = SQLiteRepository(tmp_path / "code_only_fresh.db")
    code_only_state.classifier = ClassificationService(empty_dir)
    code_only_state.retriever = DuplicateDetectionService(empty_dir)
    code_only_state.tag_classifier = MultiLabelTagService(empty_dir)
    code_only_state.startup()

    code_only_client = TestClient(create_app(state=code_only_state))
    health_resp = code_only_client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert health_resp.json()["code_model_loaded"] is True
    assert health_resp.json()["classification_model_loaded"] is False

    metrics_resp = code_only_client.get("/api/v1/metrics")
    assert metrics_resp.status_code == 200
    metrics_body = metrics_resp.json()
    assert metrics_body["overview"]["model_status"] == "loaded"
    assert metrics_body["overview"]["active_classification_model"]
    code_exps = metrics_body["code_algorithm_experiments"]
    assert any(exp["status"] == "evaluated" for exp in code_exps)


def test_spa_static_serving_when_dist_built(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>CodeQuery App</body></html>", encoding="utf-8")

    state = AppState()
    state.repo = SQLiteRepository(tmp_path / "spa.db")
    state.frontend_dist_dir = dist_dir
    state.startup()
    client = TestClient(create_app(state=state))

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "CodeQuery App" in root_resp.text

    api_miss = client.get("/api/v1/does-not-exist")
    assert api_miss.status_code == 404
    assert api_miss.json()["detail"] == "Not Found"
