"""FastAPI application entrypoint for CodeQuery Intelligence."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.database import DatabaseError, SQLiteRepository
from backend.schemas import (
    AnalyzeCodeRequest,
    AnalyzeCodeResponse,
    AnalyzeRequest,
    AnalyzeResponse,
    DatasetStatusResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MetricsResponse,
    PredictedTagItem,
    QuestionDetailResponse,
    QuestionListResponse,
    SimilarQuestionItem,
)
from backend.services import (
    ClassificationService,
    CodeAlgorithmService,
    DuplicateDetectionService,
    ModelUnavailableError,
    MultiLabelTagService,
    preprocess_analysis_request,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("codequery.api")


class AppState:
    def __init__(self) -> None:
        self.repo = SQLiteRepository(settings.database_path)
        self.classifier = ClassificationService(settings.artifacts_dir)
        self.retriever = DuplicateDetectionService(settings.artifacts_dir)
        self.tag_classifier = MultiLabelTagService(settings.artifacts_dir)
        self.code_classifier = CodeAlgorithmService(settings.artifacts_dir)
        self.frontend_dist_dir = settings.frontend_dist_dir

    def startup(self) -> None:
        self.repo.init_db()
        for loader in (
            self.classifier.load,
            self.retriever.load,
            self.tag_classifier.load,
            self.code_classifier.load,
        ):
            try:
                loader()
            except ModelUnavailableError as exc:
                logger.warning("Model startup check warning: %s", exc)
        self.repo.sync_code_evaluation_report_if_empty(
            self.code_classifier.artifacts_dir / "code_algorithms" / "active" / "evaluation_report.json"
        )


app_state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    app_state.startup()
    yield


def create_app(state: AppState | None = None) -> FastAPI:
    active_state = state or app_state

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @application.exception_handler(DatabaseError)
    async def handle_db_error(_: Request, exc: DatabaseError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": f"Database error: {exc}"},
        )

    @application.exception_handler(ModelUnavailableError)
    async def handle_model_error(_: Request, exc: ModelUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc)},
        )

    @application.get(f"{settings.api_prefix}/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        db_ok = active_state.repo.ping()
        indexed_count = active_state.repo.count_indexed_questions() if db_ok else 0
        cls_ok = active_state.classifier.loaded
        ret_ok = active_state.retriever.loaded
        code_ok = active_state.code_classifier.loaded

        if not db_ok:
            status = "unavailable"
            detail = "SQLite database connection failed."
        elif not (code_ok or (cls_ok and ret_ok)):
            status = "degraded"
            detail = (
                "Trained classification model and/or retrieval index artifacts are not loaded yet."
            )
        else:
            status = "ok"
            detail = None

        dataset_version = (
            active_state.classifier.metadata.get("dataset_version")
            if cls_ok
            else active_state.code_classifier.metadata.get("dataset_version")
            if code_ok
            else None
        )

        return HealthResponse(
            status=status,
            database_connected=db_ok,
            classification_model_loaded=cls_ok,
            retrieval_index_loaded=ret_ok,
            multilabel_model_loaded=active_state.tag_classifier.loaded,
            code_model_loaded=code_ok,
            active_model_name=active_state.classifier.metadata.get("model_name") if cls_ok else None,
            active_model_version=active_state.classifier.metadata.get("model_version")
            if cls_ok
            else None,
            active_tag_model_name=active_state.tag_classifier.metadata.get("model_name")
            if active_state.tag_classifier.loaded
            else None,
            active_tag_model_version=active_state.tag_classifier.metadata.get("model_version")
            if active_state.tag_classifier.loaded
            else None,
            active_code_model_name=active_state.code_classifier.metadata.get("model_name")
            if code_ok
            else None,
            active_code_model_version=active_state.code_classifier.metadata.get("model_version")
            if code_ok
            else None,
            dataset_version=dataset_version,
            indexed_question_count=indexed_count,
            detail=detail,
        )

    @application.post(f"{settings.api_prefix}/analyze-code", response_model=AnalyzeCodeResponse)
    def analyze_code(payload: AnalyzeCodeRequest) -> AnalyzeCodeResponse:
        if not active_state.code_classifier.loaded:
            raise ModelUnavailableError(
                "Code-only algorithm model artifacts are unavailable. Train code_algorithms first."
            )

        try:
            tag_result, clean_code, threshold = active_state.code_classifier.predict_from_code(
                payload.code
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        summary_label = (
            ", ".join(t["tag"] for t in tag_result.tags[:4])
            if tag_result.tags
            else "No algorithm tag above threshold"
        )
        title_preview = clean_code[:90] + ("..." if len(clean_code) > 90 else "")
        analysis_id, created_at = active_state.repo.save_analysis_and_results(
            title=f"[Code] {title_preview}",
            description=payload.code,
            programming_language=payload.programming_language,
            tags=[t["tag"] for t in tag_result.tags],
            preprocessed_text=clean_code,
            predicted_category=summary_label,
            category_id=None,
            model_name=str(tag_result.model_name),
            model_version=str(tag_result.model_version),
            confidence_supported=False,
            confidence_score=None,
            similar_items=[],
            retrieval_method="code_only_algorithms",
        )

        return AnalyzeCodeResponse(
            analysis_id=analysis_id,
            predicted_algorithms=[PredictedTagItem(**t) for t in tag_result.tags],
            candidate_algorithms=[PredictedTagItem(**t) for t in tag_result.candidate_tags],
            model_name=str(tag_result.model_name),
            model_version=str(tag_result.model_version),
            threshold=threshold,
            confidence_supported=bool(
                active_state.code_classifier.metadata.get("confidence_supported", False)
            ),
            note=tag_result.note,
            preprocessed_preview=clean_code[:320],
            created_at=created_at,
        )

    @application.post(f"{settings.api_prefix}/analyze", response_model=AnalyzeResponse)
    def analyze_question(payload: AnalyzeRequest) -> AnalyzeResponse:
        if not active_state.classifier.loaded:
            raise ModelUnavailableError(
                "Classification model artifacts are unavailable. Train and save a model first."
            )
        if not active_state.retriever.loaded:
            raise ModelUnavailableError(
                "Duplicate detection index is unavailable. Build the similarity index first."
            )

        preprocessed = preprocess_analysis_request(
            title=payload.title,
            description=payload.description,
            programming_language=payload.programming_language,
            tags=payload.tags,
        )
        if not preprocessed:
            raise HTTPException(
                status_code=422,
                detail="Question text contains no analyzable tokens after HTML sanitization.",
            )

        prediction = active_state.classifier.predict(preprocessed)
        tag_result = active_state.tag_classifier.predict_tags(preprocessed)
        candidates, retrieval_method, threshold = active_state.retriever.retrieve(
            preprocessed,
            top_k=settings.top_k_similar,
        )

        similar_dicts: list[dict[str, Any]] = [
            {
                "question_id": c.question_id,
                "title": c.title,
                "category": c.category,
                "tags": c.tags,
                "programming_language": c.programming_language,
                "similarity_score": c.similarity_score,
                "match_label": c.match_label,
                "is_verified_duplicate": c.is_verified_duplicate,
                "source_url": c.source_url,
                "snippet": c.snippet,
            }
            for c in candidates
        ]

        analysis_id, created_at = active_state.repo.save_analysis_and_results(
            title=payload.title,
            description=payload.description,
            programming_language=payload.programming_language,
            tags=payload.tags,
            preprocessed_text=preprocessed,
            predicted_category=prediction.predicted_category,
            category_id=prediction.category_id,
            model_name=prediction.model_name,
            model_version=prediction.model_version,
            confidence_supported=prediction.confidence_supported,
            confidence_score=prediction.confidence_score,
            similar_items=similar_dicts,
            retrieval_method=retrieval_method,
        )

        return AnalyzeResponse(
            analysis_id=analysis_id,
            predicted_category=prediction.predicted_category,
            category_id=prediction.category_id,
            model_name=prediction.model_name,
            model_version=prediction.model_version,
            confidence_supported=prediction.confidence_supported,
            confidence_score=prediction.confidence_score,
            confidence_note=prediction.confidence_note,
            predicted_tags=[PredictedTagItem(**t) for t in tag_result.tags],
            candidate_tags=[PredictedTagItem(**t) for t in tag_result.candidate_tags],
            tag_model_name=tag_result.model_name,
            tag_model_version=tag_result.model_version,
            tag_prediction_note=tag_result.note,
            preprocessed_preview=preprocessed[:320],
            similar_questions=[SimilarQuestionItem(**item) for item in similar_dicts],
            retrieval_method=retrieval_method,
            similarity_threshold=threshold,
            threshold_note=(
                "Cosine similarity measures lexical/semantic vector similarity, not duplicate probability."
            ),
            created_at=created_at,
        )

    @application.get(f"{settings.api_prefix}/questions", response_model=QuestionListResponse)
    def list_questions(
        q: str | None = Query(default=None, max_length=200),
        category: str | None = Query(default=None, max_length=100),
        language: str | None = Query(default=None, max_length=64),
        tag: str | None = Query(default=None, max_length=64),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=12, ge=1, le=50),
    ) -> QuestionListResponse:
        data = active_state.repo.get_questions(
            q=q,
            category=category,
            language=language,
            tag=tag,
            page=page,
            page_size=page_size,
        )
        return QuestionListResponse(**data)

    @application.get(
        f"{settings.api_prefix}/questions/{{question_id}}",
        response_model=QuestionDetailResponse,
    )
    def get_question(question_id: int) -> QuestionDetailResponse:
        if question_id <= 0:
            raise HTTPException(status_code=422, detail="Question ID must be a positive integer.")
        question = active_state.repo.get_question_by_id(question_id)
        if not question:
            raise HTTPException(status_code=404, detail=f"Question {question_id} not found.")
        return QuestionDetailResponse(**question)

    @application.get(f"{settings.api_prefix}/metrics", response_model=MetricsResponse)
    def get_metrics() -> MetricsResponse:
        cls_loaded = active_state.classifier.loaded
        code_loaded = active_state.code_classifier.loaded
        active_model_name = (
            active_state.classifier.metadata.get("model_name")
            if cls_loaded
            else active_state.code_classifier.metadata.get("model_name")
            if code_loaded
            else None
        )
        active_model_version = (
            active_state.classifier.metadata.get("model_version")
            if cls_loaded
            else active_state.code_classifier.metadata.get("model_version")
            if code_loaded
            else None
        )
        payload = active_state.repo.get_metrics_payload(
            active_model_name=active_model_name,
            active_model_version=active_model_version,
            model_loaded=cls_loaded or code_loaded,
        )
        return MetricsResponse(**payload)

    @application.get(f"{settings.api_prefix}/datasets/status", response_model=DatasetStatusResponse)
    def get_dataset_status() -> DatasetStatusResponse:
        active_ver = (
            active_state.classifier.metadata.get("model_version")
            if active_state.classifier.loaded
            else None
        )
        payload = active_state.repo.get_dataset_status_payload(active_ver)
        return DatasetStatusResponse(**payload)

    @application.post(f"{settings.api_prefix}/feedback", response_model=FeedbackResponse)
    def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
        saved = active_state.repo.save_feedback(
            analysis_id=payload.analysis_id,
            target_question_id=payload.target_question_id,
            rating=payload.rating,
            predicted_category_correct=payload.predicted_category_correct,
            comment=payload.comment,
        )
        if saved is None:
            raise HTTPException(
                status_code=404,
                detail=f"Analysis record {payload.analysis_id} not found.",
            )
        feedback_id, created_at = saved
        return FeedbackResponse(
            feedback_id=feedback_id,
            status="saved",
            created_at=created_at,
        )

    dist_dir = Path(active_state.frontend_dist_dir)
    index_file = dist_dir / "index.html"
    if index_file.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

        dist_root = dist_dir.resolve()

        @application.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            if full_path:
                candidate = (dist_root / full_path).resolve()
                if candidate.is_relative_to(dist_root) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_file)

    return application


app = create_app()
