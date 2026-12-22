from enum import Enum
import math
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class AnalysisStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class AssessmentCategory(str, Enum):
    likely_authentic = "likely_authentic"
    likely_ai_generated = "likely_ai_generated"
    likely_manipulated = "likely_manipulated"
    inconclusive = "inconclusive"


class SeverityLevel(str, Enum):
    info = "info"
    low = "low"
    medium = "medium"
    high = "high"


class UncertaintyLevel(str, Enum):
    low = "low"
    moderate = "moderate"
    high = "high"


class ModelOutput(BaseModel):
    """Shared Model Integration Contract for AI and Manipulation detectors."""

    model_name: str
    model_version: str
    task: str
    status: Literal["success", "unavailable", "failed"]
    prediction: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    processing_time_ms: int = Field(default=0, ge=0)
    localization_available: bool = False
    modification_regions: list[dict[str, Any]] = Field(default_factory=list)
    mask_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    overlay_path: Optional[str] = None
    error: Optional[str] = None

    @field_validator("confidence")
    @classmethod
    def _validate_finite_confidence(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not math.isfinite(v):
            raise ValueError("Confidence must be a finite number in [0.0, 1.0].")
        return v

    @model_validator(mode="after")
    def _validate_contract_consistency(self) -> "ModelOutput":
        if self.status == "success" and not (self.prediction and self.prediction.strip()):
            raise ValueError("Successful model output must include a non-empty prediction label.")
        if self.localization_available and not (self.mask_path or self.heatmap_path):
            raise ValueError("localization_available=True requires mask_path or heatmap_path.")
        return self


class ForensicFinding(BaseModel):
    """Structured finding returned by each traditional forensic module."""

    module: str
    indicator_name: str
    observed_result: str
    interpretation: str
    severity: SeverityLevel
    limitations: str
    artifact_path: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)


class ImageInfo(BaseModel):
    original_filename: str
    stored_format: str
    size_bytes: int
    width: int
    height: int
    color_mode: str
    color_profile: Optional[str] = None
    sha256: str


class EvidenceFusionSummary(BaseModel):
    overall_assessment: AssessmentCategory
    ai_assessment: AssessmentCategory
    manipulation_assessment: AssessmentCategory
    uncertainty_level: UncertaintyLevel
    supporting_indicators: list[str] = Field(default_factory=list)
    contradictory_indicators: list[str] = Field(default_factory=list)
    investigation_limitations: list[str] = Field(default_factory=list)
    reasoning: list[str] = Field(default_factory=list)
    evidence_summary: dict[str, Any] = Field(default_factory=dict)


class AnalysisResponse(BaseModel):
    analysis_id: str
    status: AnalysisStatus
    progress_percent: int = Field(default=100, ge=0, le=100)
    overall_assessment: AssessmentCategory
    ai_assessment: AssessmentCategory
    manipulation_assessment: AssessmentCategory
    uncertainty_level: UncertaintyLevel
    image_info: Optional[ImageInfo] = None
    ai_detection: ModelOutput
    manipulation_detection: ModelOutput
    metadata: dict[str, Any] = Field(default_factory=dict)
    forensic_findings: list[ForensicFinding] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    evidence_fusion: EvidenceFusionSummary
    created_at: str
    completed_at: Optional[str] = None
    error_message: Optional[str] = None


class AnalysisSummaryItem(BaseModel):
    analysis_id: str
    status: AnalysisStatus
    overall_assessment: AssessmentCategory
    uncertainty_level: UncertaintyLevel
    original_filename: Optional[str] = None
    sha256: Optional[str] = None
    created_at: str


class AnalysisListResponse(BaseModel):
    items: list[AnalysisSummaryItem]
    total: int
    limit: int
    offset: int


class ModelStatusDetail(BaseModel):
    task: str
    model_name: str
    model_version: str
    available: bool
    weights_dir: str
    expected_files: list[str]
    notes: str


class ModelsStatusResponse(BaseModel):
    ai_detector: ModelStatusDetail
    manipulation_detector: ModelStatusDetail


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    database: str
    models: dict[str, bool]
