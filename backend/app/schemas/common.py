from enum import Enum
from pydantic import BaseModel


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


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    models: dict[str, bool]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
