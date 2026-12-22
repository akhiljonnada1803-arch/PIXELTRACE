from typing import Any, Optional
from pydantic import BaseModel
from app.schemas.common import AnalysisStatus, AssessmentCategory
from app.schemas.models import ModelOutput


class ImageInfo(BaseModel):
    original_filename: str
    stored_format: str
    size_bytes: int
    width: int
    height: int
    sha256: str


class AnalysisResponse(BaseModel):
    analysis_id: str
    status: AnalysisStatus
    overall_assessment: AssessmentCategory
    image_info: Optional[ImageInfo] = None
    ai_detection: ModelOutput
    manipulation_detection: ModelOutput
    metadata: dict[str, Any]
    forensic_analysis: dict[str, Any]
    evidence_summary: dict[str, Any]
    created_at: str
