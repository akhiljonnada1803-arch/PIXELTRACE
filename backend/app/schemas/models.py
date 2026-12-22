from typing import Literal, Optional
from pydantic import BaseModel, Field


class ModelOutput(BaseModel):
    """Shared Model Integration Contract (PRD Section 11)."""

    model_name: str
    model_version: str
    task: str
    status: Literal["success", "unavailable", "failed"]
    prediction: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    processing_time_ms: int = Field(default=0, ge=0)
    localization_available: bool = False
    mask_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    overlay_path: Optional[str] = None
    error: Optional[str] = None
