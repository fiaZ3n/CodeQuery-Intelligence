"""Inference services connecting trained NLP artifacts to the FastAPI layer."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from nlp.categories import CATEGORY_TO_ID
from nlp.preprocess import combine_question_fields, preprocess_code_for_nlp
from nlp.tags_taxonomy import TAG_TO_GROUP

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when required trained model or index artifacts are missing or invalid."""


@dataclass
class ClassificationPrediction:
    predicted_category: str
    category_id: int | None
    model_name: str
    model_version: str
    confidence_supported: bool
    confidence_score: float | None
    confidence_note: str | None


@dataclass
class RetrievalCandidate:
    question_id: int
    title: str
    category: str | None
    tags: list[str]
    programming_language: str | None
    similarity_score: float
    match_label: str
    is_verified_duplicate: bool
    source_url: str | None
    snippet: str


class ClassificationService:
    """Loads versioned TF-IDF + classifier artifacts safely for inference."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.loaded = False
        self.model: Any = None
        self.vectorizer: Any = None
        self.metadata: dict[str, Any] = {}

    def load(self) -> bool:
        cls_dir = self.artifacts_dir / "classification" / "active"
        manifest_path = cls_dir / "metadata.json"
        vec_path = cls_dir / "vectorizer.joblib"
        model_path = cls_dir / "classifier.joblib"

        if not (manifest_path.is_file() and vec_path.is_file() and model_path.is_file()):
            self.loaded = False
            logger.info("Classification artifacts not found in %s", cls_dir)
            return False

        try:
            self.metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.vectorizer = joblib.load(vec_path)
            self.model = joblib.load(model_path)
            self.loaded = True
            logger.info(
                "Loaded classification model %s v%s",
                self.metadata.get("model_name"),
                self.metadata.get("model_version"),
            )
            return True
        except Exception as exc:
            self.loaded = False
            logger.exception("Failed to load classification artifacts from %s", cls_dir)
            raise ModelUnavailableError(f"Failed to load classification artifacts: {exc}") from exc

    def predict(self, normalized_text: str) -> ClassificationPrediction:
        if not self.loaded or self.model is None or self.vectorizer is None:
            raise ModelUnavailableError(
                "Classification model artifacts are unavailable. Train and save a model before running analysis."
            )

        if not normalized_text.strip():
            raise ValueError("Preprocessed question text cannot be empty.")

        features = self.vectorizer.transform([normalized_text])
        pred_label = str(self.model.predict(features)[0])

        confidence_supported = False
        confidence_score: float | None = None
        confidence_note: str | None = None

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features)[0]
            confidence_supported = True
            confidence_score = float(np.max(probs))
        else:
            confidence_note = (
                "Active linear margin classifier does not output calibrated probabilities."
            )

        return ClassificationPrediction(
            predicted_category=pred_label,
            category_id=CATEGORY_TO_ID.get(pred_label),
            model_name=str(self.metadata.get("model_name", "Unknown Classifier")),
            model_version=str(self.metadata.get("model_version", "unknown")),
            confidence_supported=confidence_supported,
            confidence_score=confidence_score,
            confidence_note=confidence_note,
        )


class DuplicateDetectionService:
    """Loads versioned TF-IDF similarity index and executes top-K cosine retrieval."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.loaded = False
        self.vectorizer: Any = None
        self.matrix: Any = None
        self.records: list[dict[str, Any]] = []
        self.metadata: dict[str, Any] = {}

    def load(self) -> bool:
        ret_dir = self.artifacts_dir / "retrieval" / "active"
        manifest_path = ret_dir / "metadata.json"
        vec_path = ret_dir / "vectorizer.joblib"
        matrix_path = ret_dir / "question_matrix.joblib"
        records_path = ret_dir / "records.json"

        if not (
            manifest_path.is_file()
            and vec_path.is_file()
            and matrix_path.is_file()
            and records_path.is_file()
        ):
            self.loaded = False
            logger.info("Retrieval index artifacts not found in %s", ret_dir)
            return False

        try:
            self.metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.vectorizer = joblib.load(vec_path)
            self.matrix = joblib.load(matrix_path)
            self.records = json.loads(records_path.read_text(encoding="utf-8"))
            self.loaded = True
            logger.info(
                "Loaded retrieval index (%d questions, method=%s)",
                len(self.records),
                self.metadata.get("method_name"),
            )
            return True
        except Exception as exc:
            self.loaded = False
            logger.exception("Failed to load retrieval artifacts from %s", ret_dir)
            raise ModelUnavailableError(f"Failed to load retrieval artifacts: {exc}") from exc

    def _label_similarity(self, score: float, threshold: float | None) -> str:
        if threshold is None:
            return "Ranked Similarity Candidate"
        if score >= threshold:
            return "Above Validated Threshold"
        if score >= threshold * 0.65:
            return "Moderate Similarity Candidate"
        return "Low Similarity Candidate"

    def retrieve(
        self,
        normalized_text: str,
        *,
        top_k: int = 5,
        exclude_question_id: int | None = None,
    ) -> tuple[list[RetrievalCandidate], str, float | None]:
        if not self.loaded or self.vectorizer is None or self.matrix is None:
            raise ModelUnavailableError(
                "Duplicate detection index is unavailable. Build the similarity index before running analysis."
            )

        if not normalized_text.strip() or not self.records:
            return (
                [],
                str(self.metadata.get("method_name", "TF-IDF + Cosine Similarity")),
                self.metadata.get("validated_threshold"),
            )

        query_vec = self.vectorizer.transform([normalized_text])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        ranked_indices = np.argsort(-scores)

        threshold = self.metadata.get("validated_threshold")
        threshold_float = float(threshold) if threshold is not None else None
        method_name = str(self.metadata.get("method_name", "TF-IDF + Cosine Similarity"))

        results: list[RetrievalCandidate] = []
        for idx in ranked_indices:
            rec = self.records[int(idx)]
            qid = int(rec["question_id"])
            if exclude_question_id is not None and qid == exclude_question_id:
                continue
            score = float(scores[int(idx)])
            if score <= 0.0:
                continue
            body_clean = str(rec.get("body_clean") or "")
            snippet = body_clean[:220] + ("..." if len(body_clean) > 220 else "")
            results.append(
                RetrievalCandidate(
                    question_id=qid,
                    title=str(rec.get("title") or ""),
                    category=rec.get("category"),
                    tags=list(rec.get("tags") or []),
                    programming_language=rec.get("programming_language"),
                    similarity_score=round(score, 6),
                    match_label=self._label_similarity(score, threshold_float),
                    is_verified_duplicate=False,
                    source_url=rec.get("source_url"),
                    snippet=snippet,
                )
            )
            if len(results) >= top_k:
                break

        return results, method_name, threshold_float


def preprocess_analysis_request(
    title: str,
    description: str,
    programming_language: str | None = None,
    tags: list[str] | None = None,
) -> str:
    """Apply the identical shared NLP preprocessing pipeline at inference time."""
    return combine_question_fields(
        title=title,
        body=description,
        programming_language=programming_language,
        tags=tags,
    )


@dataclass
class MultiLabelTagResult:
    tags: list[dict[str, Any]]
    candidate_tags: list[dict[str, Any]]
    model_name: str | None
    model_version: str | None
    note: str | None


class MultiLabelTagService:
    """Loads versioned TF-IDF + multi-label classifier for competitive programming tags."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.loaded = False
        self.vectorizer: Any = None
        self.model: Any = None
        self.mlb: Any = None
        self.metadata: dict[str, Any] = {}

    def load(self) -> bool:
        tag_dir = self.artifacts_dir / "multilabel_tags" / "active"
        manifest_path = tag_dir / "metadata.json"
        vec_path = tag_dir / "vectorizer.joblib"
        model_path = tag_dir / "classifier.joblib"
        mlb_path = tag_dir / "mlb.joblib"

        if not (
            manifest_path.is_file()
            and vec_path.is_file()
            and model_path.is_file()
            and mlb_path.is_file()
        ):
            self.loaded = False
            logger.info("Multi-label tag artifacts not found in %s", tag_dir)
            return False

        try:
            self.metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.vectorizer = joblib.load(vec_path)
            self.model = joblib.load(model_path)
            self.mlb = joblib.load(mlb_path)
            self.loaded = True
            logger.info(
                "Loaded multi-label tag model %s v%s (%d tags)",
                self.metadata.get("model_name"),
                self.metadata.get("model_version"),
                len(self.metadata.get("active_tags", [])),
            )
            return True
        except Exception as exc:
            self.loaded = False
            logger.exception("Failed to load multi-label tag artifacts from %s", tag_dir)
            raise ModelUnavailableError(f"Failed to load multi-label tag artifacts: {exc}") from exc

    def predict_tags(self, normalized_text: str) -> MultiLabelTagResult:
        if not self.loaded or self.model is None or self.vectorizer is None or self.mlb is None:
            return MultiLabelTagResult(
                tags=[],
                candidate_tags=[],
                model_name=None,
                model_version=None,
                note="Multi-label tag classifier is not loaded.",
            )

        if not normalized_text.strip():
            return MultiLabelTagResult(
                tags=[],
                candidate_tags=[],
                model_name=str(self.metadata.get("model_name")),
                model_version=str(self.metadata.get("model_version")),
                note="Empty preprocessed input.",
            )

        features = self.vectorizer.transform([normalized_text])
        threshold = float(self.metadata.get("validated_threshold", 0.5))
        classes = list(self.mlb.classes_)

        if hasattr(self.model, "predict_proba"):
            raw = self.model.predict_proba(features)
            if isinstance(raw, list):
                scores = np.array([p[0, 1] if p.shape[1] > 1 else p[0, 0] for p in raw])
            else:
                scores = np.asarray(raw)[0]
            supports_proba = True
        else:
            scores = np.asarray(self.model.decision_function(features))[0]
            supports_proba = False

        ranked_indices = np.argsort(-scores)
        predicted: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []

        for idx in ranked_indices:
            sc = float(scores[int(idx)])
            tag = str(classes[int(idx)])
            is_above = sc >= threshold
            item = {
                "tag": tag,
                "group": TAG_TO_GROUP.get(tag, "Other"),
                "above_threshold": is_above,
                "confidence_supported": supports_proba,
                "confidence_score": round(sc, 4) if supports_proba else None,
            }
            if is_above:
                predicted.append(item)
            elif len(candidates) < 5:
                candidates.append(item)

        note: str | None = None
        if not predicted:
            note = f"No tags exceeded the validated threshold ({threshold:.2f}); showing top 5 ranked candidates."
        elif not supports_proba:
            note = "Predicted via linear SVM One-vs-Rest decision margins above validated threshold."

        return MultiLabelTagResult(
            tags=predicted,
            candidate_tags=candidates,
            model_name=str(self.metadata.get("model_name")),
            model_version=str(self.metadata.get("model_version")),
            note=note,
        )


class CodeAlgorithmService:
    """Loads code-only TF-IDF + multi-label classifier for Algorithms & Techniques."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.loaded = False
        self.vectorizer: Any = None
        self.model: Any = None
        self.mlb: Any = None
        self.metadata: dict[str, Any] = {}

    def load(self) -> bool:
        code_dir = self.artifacts_dir / "code_algorithms" / "active"
        manifest_path = code_dir / "metadata.json"
        vec_path = code_dir / "vectorizer.joblib"
        model_path = code_dir / "classifier.joblib"
        mlb_path = code_dir / "mlb.joblib"

        if not (
            manifest_path.is_file()
            and vec_path.is_file()
            and model_path.is_file()
            and mlb_path.is_file()
        ):
            self.loaded = False
            logger.info("Code-only algorithm artifacts not found in %s", code_dir)
            return False

        try:
            self.metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.vectorizer = joblib.load(vec_path)
            self.model = joblib.load(model_path)
            self.mlb = joblib.load(mlb_path)
            self.loaded = True
            logger.info(
                "Loaded code-only algorithm model %s v%s (%d tags)",
                self.metadata.get("model_name"),
                self.metadata.get("model_version"),
                len(self.metadata.get("active_tags", [])),
            )
            return True
        except Exception as exc:
            self.loaded = False
            logger.exception("Failed to load code-only algorithm artifacts from %s", code_dir)
            raise ModelUnavailableError(
                f"Failed to load code-only algorithm artifacts: {exc}"
            ) from exc

    def predict_from_code(self, raw_code: str) -> tuple[MultiLabelTagResult, str, float]:
        if not self.loaded or self.model is None or self.vectorizer is None or self.mlb is None:
            raise ModelUnavailableError(
                "Code-only algorithm model artifacts are unavailable. Train code_algorithms first."
            )

        clean_code = preprocess_code_for_nlp(raw_code)
        if len(clean_code) < 10:
            raise ValueError(
                "Submitted code has insufficient non-comment code tokens after preprocessing."
            )

        features = self.vectorizer.transform([clean_code])
        threshold = float(self.metadata.get("validated_threshold", 0.5))
        classes = list(self.mlb.classes_)

        if hasattr(self.model, "predict_proba"):
            raw = self.model.predict_proba(features)
            if isinstance(raw, list):
                scores = np.array([p[0, 1] if p.shape[1] > 1 else p[0, 0] for p in raw])
            else:
                scores = np.asarray(raw)[0]
            supports_proba = True
        else:
            scores = np.asarray(self.model.decision_function(features))[0]
            supports_proba = False

        ranked_indices = np.argsort(-scores)
        predicted: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []

        for idx in ranked_indices:
            sc = float(scores[int(idx)])
            tag = str(classes[int(idx)])
            is_above = sc >= threshold
            item = {
                "tag": tag,
                "group": TAG_TO_GROUP.get(tag, "Algorithms & Techniques"),
                "above_threshold": is_above,
                "confidence_supported": supports_proba,
                "confidence_score": round(sc, 4) if supports_proba else None,
            }
            if is_above:
                predicted.append(item)
            elif len(candidates) < 5:
                candidates.append(item)

        note: str | None = None
        if not predicted:
            note = (
                f"No algorithm/technique tag crossed the validated threshold ({threshold:.2f}); "
                "showing top 5 ranked candidates from source code."
            )
        elif not supports_proba:
            note = "Predicted purely from source code via linear margin classifier."

        result = MultiLabelTagResult(
            tags=predicted,
            candidate_tags=candidates,
            model_name=str(self.metadata.get("model_name")),
            model_version=str(self.metadata.get("model_version")),
            note=note,
        )
        return result, clean_code, threshold
