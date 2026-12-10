"""Strict Pydantic request/response contracts for CodeQuery Intelligence API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    database_connected: bool
    classification_model_loaded: bool
    retrieval_index_loaded: bool
    multilabel_model_loaded: bool = False
    code_model_loaded: bool = False
    active_model_name: str | None = None
    active_model_version: str | None = None
    active_tag_model_name: str | None = None
    active_tag_model_version: str | None = None
    active_code_model_name: str | None = None
    active_code_model_version: str | None = None
    dataset_version: str | None = None
    indexed_question_count: int = 0
    detail: str | None = None


class AnalyzeRequest(BaseModel):
    title: str = Field(..., min_length=5, max_length=300)
    description: str = Field(..., min_length=15, max_length=10000)
    programming_language: str | None = Field(default=None, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("title", "description", mode="before")
    @classmethod
    def strip_required_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("tags", mode="before")
    @classmethod
    def clean_tags(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip().lower() for item in value if str(item).strip()][:10]
        return []


class SimilarQuestionItem(BaseModel):
    question_id: int
    title: str
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    programming_language: str | None = None
    similarity_score: float
    match_label: str
    is_verified_duplicate: bool = False
    source_url: str | None = None
    snippet: str


class PredictedTagItem(BaseModel):
    tag: str
    group: str
    above_threshold: bool = True
    confidence_supported: bool = False
    confidence_score: float | None = None


class AnalyzeResponse(BaseModel):
    analysis_id: int
    predicted_category: str
    category_id: int | None = None
    model_name: str
    model_version: str
    confidence_supported: bool
    confidence_score: float | None = None
    confidence_note: str | None = None
    predicted_tags: list[PredictedTagItem] = Field(default_factory=list)
    candidate_tags: list[PredictedTagItem] = Field(default_factory=list)
    tag_model_name: str | None = None
    tag_model_version: str | None = None
    tag_prediction_note: str | None = None
    preprocessed_preview: str
    similar_questions: list[SimilarQuestionItem]
    retrieval_method: str
    similarity_threshold: float | None = None
    threshold_note: str
    created_at: str


class AnalyzeCodeRequest(BaseModel):
    code: str = Field(..., min_length=20, max_length=20000)
    programming_language: str | None = Field(default=None, max_length=64)

    @field_validator("code", mode="before")
    @classmethod
    def strip_code(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class AnalyzeCodeResponse(BaseModel):
    analysis_id: int
    predicted_algorithms: list[PredictedTagItem]
    candidate_algorithms: list[PredictedTagItem]
    model_name: str
    model_version: str
    threshold: float
    confidence_supported: bool
    note: str | None = None
    preprocessed_preview: str
    created_at: str


class QuestionSummaryItem(BaseModel):
    question_id: int
    title: str
    category: str | None = None
    programming_language: str | None = None
    tags: list[str] = Field(default_factory=list)
    source_url: str | None = None
    creation_date: str | None = None
    duplicate_count: int = 0


class QuestionListResponse(BaseModel):
    items: list[QuestionSummaryItem]
    total: int
    page: int
    page_size: int
    total_pages: int
    available_categories: list[str]
    available_languages: list[str]


class DuplicateLinkItem(BaseModel):
    related_question_id: int
    title: str | None = None
    source_url: str | None = None
    link_type: str


class QuestionDetailResponse(BaseModel):
    question_id: int
    title: str
    body_raw: str
    body_clean: str
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    programming_language: str | None = None
    source_url: str | None = None
    creation_date: str | None = None
    duplicate_links: list[DuplicateLinkItem] = Field(default_factory=list)


class RecentAnalysisItem(BaseModel):
    analysis_id: int
    title: str
    predicted_category: str
    model_name: str
    top_similarity_score: float | None = None
    created_at: str


class CategoryCountItem(BaseModel):
    category: str
    count: int


class ClassificationExperimentItem(BaseModel):
    model_key: str
    model_name: str
    status: Literal["evaluated", "not_evaluated"]
    accuracy: float | None = None
    macro_precision: float | None = None
    macro_recall: float | None = None
    macro_f1: float | None = None
    weighted_f1: float | None = None
    confusion_matrix: list[list[int]] | None = None
    labels: list[str] = Field(default_factory=list)
    split_evaluated: str | None = None
    is_selected: bool = False
    model_version: str | None = None
    evaluated_at: str | None = None


class DuplicateExperimentItem(BaseModel):
    method_key: str
    method_name: str
    representation: str
    status: Literal["evaluated", "not_evaluated"]
    k: int | None = None
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    f1_at_threshold: float | None = None
    validated_threshold: float | None = None
    avg_retrieval_latency_ms: float | None = None
    notes: str | None = None
    evaluated_at: str | None = None


class OverviewMetricsBlock(BaseModel):
    indexed_questions: int
    supported_categories: list[str]
    verified_duplicate_relationships: int
    active_classification_model: str | None = None
    active_model_version: str | None = None
    recent_analyses: list[RecentAnalysisItem]
    category_distribution: list[CategoryCountItem]
    dataset_status: str
    model_status: str


class MultiLabelExperimentItem(BaseModel):
    model_key: str
    model_name: str
    status: Literal["evaluated", "not_evaluated"]
    micro_precision: float | None = None
    micro_recall: float | None = None
    micro_f1: float | None = None
    macro_precision: float | None = None
    macro_recall: float | None = None
    macro_f1: float | None = None
    hamming_loss: float | None = None
    exact_match_ratio: float | None = None
    validated_threshold: float | None = None
    tag_count: int | None = None
    is_selected: bool = False
    model_version: str | None = None
    evaluated_at: str | None = None


class MetricsResponse(BaseModel):
    overview: OverviewMetricsBlock
    classification_experiments: list[ClassificationExperimentItem]
    duplicate_experiments: list[DuplicateExperimentItem]
    multilabel_experiments: list[MultiLabelExperimentItem] = Field(default_factory=list)
    code_algorithm_experiments: list[MultiLabelExperimentItem] = Field(default_factory=list)
    supported_tags: list[str] = Field(default_factory=list)


class DatasetStatusResponse(BaseModel):
    dataset_source: str | None = None
    dataset_version: str | None = None
    imported_question_count: int
    processed_question_count: int
    invalid_record_count: int
    missing_values_summary: dict[str, int]
    category_distribution: list[CategoryCountItem]
    duplicate_relationship_count: int
    preprocessing_status: str
    active_model_version: str | None = None
    latest_training_status: str
    split_summary: dict[str, int] | None = None
    last_updated_at: str | None = None


class FeedbackRequest(BaseModel):
    analysis_id: int = Field(..., gt=0)
    target_question_id: int | None = Field(default=None, gt=0)
    rating: Literal["helpful", "not_helpful", "confirmed_duplicate", "not_duplicate"]
    predicted_category_correct: bool | None = None
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    feedback_id: int
    status: str
    created_at: str
