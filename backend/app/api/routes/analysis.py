from datetime import datetime, timezone
from uuid import uuid4
from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from app.api.dependencies import (
    get_analysis_store,
    get_file_store,
    get_forensic_service,
    get_fusion_engine,
    get_image_service,
    get_model_service,
    get_settings,
)
from app.core.config import Settings
from app.core.exceptions import AnalysisNotFoundError, PayloadTooLargeError, ResourceUnavailableError
from app.core.logging import get_logger
from app.core.security import resolve_safe_path, validate_analysis_id
from app.models.schemas import (
    AnalysisListResponse,
    AnalysisResponse,
    AnalysisStatus,
    AssessmentCategory,
    EvidenceFusionSummary,
    ModelOutput,
    UncertaintyLevel,
)
from app.services.evidence_fusion import EvidenceFusionEngine
from app.services.forensic_service import ForensicService
from app.services.image_service import ImageService, PreparedImage
from app.services.model_service import ModelService
from app.storage.analysis_store import AnalysisStore
from app.storage.file_store import FileStore

router = APIRouter(tags=["analysis"])
logger = get_logger(__name__)


def _execute_pipeline(
    analysis_id: str,
    created_at: str,
    prepared: PreparedImage,
    file_store: FileStore,
    model_service: ModelService,
    forensic_service: ForensicService,
    fusion_engine: EvidenceFusionEngine,
    analysis_store: AnalysisStore,
) -> AnalysisResponse:
    try:
        working_path = prepared.paths.working_path
        ai_result, manipulation_result = model_service.run_all(working_path, analysis_id)
        forensic_bundle = forensic_service.analyze(working_path, analysis_id)
        fusion = fusion_engine.fuse(
            ai_result=ai_result,
            manipulation_result=manipulation_result,
            forensic_findings=forensic_bundle.findings,
        )

        artifacts = dict(forensic_bundle.artifacts)
        if manipulation_result.localization_available and manipulation_result.heatmap_path:
            artifacts["manipulation_heatmap"] = manipulation_result.heatmap_path
        if manipulation_result.localization_available and manipulation_result.mask_path:
            artifacts["manipulation_mask"] = manipulation_result.mask_path
        if manipulation_result.localization_available and manipulation_result.overlay_path:
            artifacts["manipulation_overlay"] = manipulation_result.overlay_path
        highlight_rel = f"{analysis_id}/manipulation_highlight.png"
        if manipulation_result.localization_available and (forensic_service.settings.OUTPUTS_DIR / highlight_rel).is_file():
            artifacts["manipulation_highlight"] = highlight_rel

        result = AnalysisResponse(
            analysis_id=analysis_id,
            status=AnalysisStatus.completed,
            progress_percent=100,
            overall_assessment=fusion.overall_assessment,
            ai_assessment=fusion.ai_assessment,
            manipulation_assessment=fusion.manipulation_assessment,
            uncertainty_level=fusion.uncertainty_level,
            image_info=prepared.info,
            ai_detection=ai_result,
            manipulation_detection=manipulation_result,
            metadata=forensic_bundle.metadata,
            forensic_findings=forensic_bundle.findings,
            artifacts=artifacts,
            evidence_fusion=fusion,
            created_at=created_at,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        analysis_store.save(result)
        return result
    except Exception as exc:
        logger.exception("Pipeline failed for analysis_id=%s", analysis_id)
        failed = AnalysisResponse(
            analysis_id=analysis_id,
            status=AnalysisStatus.failed,
            progress_percent=100,
            overall_assessment=AssessmentCategory.inconclusive,
            ai_assessment=AssessmentCategory.inconclusive,
            manipulation_assessment=AssessmentCategory.inconclusive,
            uncertainty_level=UncertaintyLevel.high,
            image_info=prepared.info,
            ai_detection=ModelOutput(
                model_name="ai-generation-detector",
                model_version="unloaded",
                task="ai_generation",
                status="failed",
                error="Pipeline execution error.",
            ),
            manipulation_detection=ModelOutput(
                model_name="manipulation-localization-detector",
                model_version="unloaded",
                task="manipulation",
                status="failed",
                error="Pipeline execution error.",
            ),
            evidence_fusion=EvidenceFusionSummary(
                overall_assessment=AssessmentCategory.inconclusive,
                ai_assessment=AssessmentCategory.inconclusive,
                manipulation_assessment=AssessmentCategory.inconclusive,
                uncertainty_level=UncertaintyLevel.high,
            ),
            created_at=created_at,
            completed_at=datetime.now(timezone.utc).isoformat(),
            error_message=f"Processing failed ({type(exc).__name__}).",
        )
        analysis_store.save(failed)
        return failed
    finally:
        file_store.cleanup_working_copy(prepared.paths)


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    async_mode: bool = Query(default=False, description="Process asynchronously in background"),
    image_service: ImageService = Depends(get_image_service),
    file_store: FileStore = Depends(get_file_store),
    model_service: ModelService = Depends(get_model_service),
    forensic_service: ForensicService = Depends(get_forensic_service),
    fusion_engine: EvidenceFusionEngine = Depends(get_fusion_engine),
    analysis_store: AnalysisStore = Depends(get_analysis_store),
) -> AnalysisResponse:
    analysis_id = uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    max_bytes = image_service.settings.max_upload_bytes
    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise PayloadTooLargeError(
                f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
            )
        chunks.append(chunk)
    raw_bytes = b"".join(chunks)
    prepared = image_service.ingest(analysis_id=analysis_id, filename=file.filename, data=raw_bytes)

    if async_mode:
        pending = AnalysisResponse(
            analysis_id=analysis_id,
            status=AnalysisStatus.processing,
            progress_percent=15,
            overall_assessment=AssessmentCategory.inconclusive,
            ai_assessment=AssessmentCategory.inconclusive,
            manipulation_assessment=AssessmentCategory.inconclusive,
            uncertainty_level=UncertaintyLevel.high,
            image_info=prepared.info,
            ai_detection=ModelOutput(
                model_name="ai-generation-detector",
                model_version="pending",
                task="ai_generation",
                status="unavailable",
                error="Analysis queued.",
            ),
            manipulation_detection=ModelOutput(
                model_name="manipulation-localization-detector",
                model_version="pending",
                task="manipulation",
                status="unavailable",
                error="Analysis queued.",
            ),
            evidence_fusion=EvidenceFusionSummary(
                overall_assessment=AssessmentCategory.inconclusive,
                ai_assessment=AssessmentCategory.inconclusive,
                manipulation_assessment=AssessmentCategory.inconclusive,
                uncertainty_level=UncertaintyLevel.high,
            ),
            created_at=created_at,
        )
        analysis_store.save(pending)
        background_tasks.add_task(
            _execute_pipeline,
            analysis_id,
            created_at,
            prepared,
            file_store,
            model_service,
            forensic_service,
            fusion_engine,
            analysis_store,
        )
        return pending

    return await run_in_threadpool(
        _execute_pipeline,
        analysis_id=analysis_id,
        created_at=created_at,
        prepared=prepared,
        file_store=file_store,
        model_service=model_service,
        forensic_service=forensic_service,
        fusion_engine=fusion_engine,
        analysis_store=analysis_store,
    )


@router.get("/analysis", response_model=AnalysisListResponse)
def list_analyses(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    analysis_store: AnalysisStore = Depends(get_analysis_store),
) -> AnalysisListResponse:
    return analysis_store.list_analyses(limit=limit, offset=offset)


@router.get("/analysis/{analysis_id}", response_model=AnalysisResponse)
@router.get("/results/{analysis_id}", response_model=AnalysisResponse, include_in_schema=False)
def get_analysis_result(
    analysis_id: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
) -> AnalysisResponse:
    validate_analysis_id(analysis_id)
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    return result


@router.get("/analysis/{analysis_id}/artifacts/{artifact_name}")
def get_analysis_artifact(
    analysis_id: str,
    artifact_name: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
    app_settings: Settings = Depends(get_settings),
) -> FileResponse:
    validate_analysis_id(analysis_id)
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    rel = result.artifacts.get(artifact_name)
    if not rel:
        raise ResourceUnavailableError(f"Artifact '{artifact_name}' is not available.", status_code=404)
    artifact_path = resolve_safe_path(app_settings.OUTPUTS_DIR, rel)
    if not artifact_path.is_file():
        raise ResourceUnavailableError("Artifact file could not be located.", status_code=404)
    return FileResponse(artifact_path)


@router.get("/results/{analysis_id}/heatmap", include_in_schema=False)
def get_analysis_heatmap_legacy(
    analysis_id: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
    app_settings: Settings = Depends(get_settings),
) -> FileResponse:
    return get_analysis_artifact(analysis_id, "manipulation_heatmap", analysis_store, app_settings)
