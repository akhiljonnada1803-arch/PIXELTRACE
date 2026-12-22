from fastapi import APIRouter, Depends
from app.api.dependencies import get_ai_detector, get_manipulation_detector
from app.core.config import settings
from app.schemas.common import HealthResponse
from app.services.ai_detector import AIDetectorService
from app.services.manipulation_detector import ManipulationDetectorService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    ai_detector: AIDetectorService = Depends(get_ai_detector),
    manipulation_detector: ManipulationDetectorService = Depends(get_manipulation_detector),
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        models={
            "ai_detector": ai_detector.is_available(),
            "manipulation_detector": manipulation_detector.is_available(),
        },
    )
