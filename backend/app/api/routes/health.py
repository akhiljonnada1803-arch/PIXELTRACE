from fastapi import APIRouter, Depends
from app.api.dependencies import get_analysis_store, get_model_service
from app.core.config import settings
from app.models.schemas import HealthResponse, ModelsStatusResponse
from app.services.model_service import ModelService
from app.storage.analysis_store import AnalysisStore

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    analysis_store: AnalysisStore = Depends(get_analysis_store),
    model_service: ModelService = Depends(get_model_service),
) -> HealthResponse:
    db_status = "ok" if analysis_store.ping() else "error"
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        database=db_status,
        models={
            "ai_detector": model_service.ai_detector.is_available(),
            "manipulation_detector": model_service.manipulation_detector.is_available(),
        },
    )


@router.get("/models/status", response_model=ModelsStatusResponse)
def models_status(model_service: ModelService = Depends(get_model_service)) -> ModelsStatusResponse:
    return model_service.get_status()
