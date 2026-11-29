"""Pydantic request and response schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    models_available: dict[str, bool]


class PresetBundle(BaseModel):
    id: str
    label: str
    description: str
    template: dict[str, Any]
    answer_key: dict[str, Any]
    scoring: dict[str, Any]
    dip_params: dict[str, Any]
    mapping_entries: list[dict[str, Any]]
    mapping_csv: str


class PresetsListResponse(BaseModel):
    presets: list[PresetBundle]


class ConfigValidationRequest(BaseModel):
    template: Optional[dict[str, Any]] = None
    answer_key: Optional[dict[str, Any]] = None
    scoring: Optional[dict[str, Any]] = None
    dip_params: Optional[dict[str, Any]] = None
    mapping_entries: Optional[list[dict[str, Any]]] = None


class ConfigValidationErrorItem(BaseModel):
    section: str
    loc: str
    message: str


class ConfigValidationResponse(BaseModel):
    valid: bool
    errors: list[ConfigValidationErrorItem] = Field(default_factory=list)
    normalized: dict[str, Any] = Field(default_factory=dict)


class MappingParseRequest(BaseModel):
    csv_text: str


class MappingExportRequest(BaseModel):
    entries: list[dict[str, Any]]


class SampleSheetItem(BaseModel):
    id: str
    label: str
    dataset: str
    recommended_preset: str
    notes: str


class SampleBatchPreset(BaseModel):
    id: str
    label: str
    recommended_preset: str
    count: int
    description: str


class SamplesListResponse(BaseModel):
    samples: list[SampleSheetItem]
    batch_presets: list[SampleBatchPreset]


class QuestionOutcomeDTO(BaseModel):
    question_number: int
    selected: list[str]
    correct_answer: Optional[str]
    outcome: str
    marks_awarded: float
    low_contrast: bool
    max_mark_score: float = 0.0
    option_scores: dict[str, float] = Field(default_factory=dict)


class SheetEvaluationDTO(BaseModel):
    sheet_id: str
    classifier_mode: Literal["dip", "tiny_cnn", "rbf_svm"] = "dip"
    embedded_code: Optional[str] = None
    decode_mode: str
    code_status: str
    roll_no: Optional[str] = None
    candidate_name: str = ""
    booklet_set: str
    set_source: str
    total_score: float
    max_possible_score: float
    percentage: float
    correct_count: int
    wrong_count: int
    unattempted_count: int
    multi_marked_count: int
    low_contrast_count: int
    registration_method: str
    skew_angle_deg: float
    alignment_confidence: float
    review_required: bool
    flags: list[str]
    stage_timings_ms: dict[str, float]
    questions: list[QuestionOutcomeDTO]
    annotated_url: Optional[str] = None


class EvaluateSingleResponse(BaseModel):
    evaluation: SheetEvaluationDTO
    stages: dict[str, str] = Field(default_factory=dict)


class ItemStatDTO(BaseModel):
    question_number: int
    total_sheets: int
    correct: int
    wrong: int
    unattempted: int
    multi_marked: int
    accuracy_pct: float


class BatchSummaryDTO(BaseModel):
    run_id: str
    total_sheets: int
    flagged_count: int
    mean_score: float
    mean_percentage: float
    mean_total_ms: float
    p95_total_ms: float
    artifacts: dict[str, str]


class EvaluateBatchResponse(BaseModel):
    summary: BatchSummaryDTO
    results: list[SheetEvaluationDTO]
    review_queue: list[SheetEvaluationDTO]
    item_analysis: list[ItemStatDTO]


class BenchmarkFigureItem(BaseModel):
    name: str
    title: str
    url: str


class BenchmarkSummaryResponse(BaseModel):
    available: bool
    summary: Optional[dict[str, Any]] = None
    figures: list[BenchmarkFigureItem] = Field(default_factory=list)
