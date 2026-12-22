from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Optional
from uuid import uuid4
from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse
from app.api.dependencies import (
    get_ai_detector,
    get_analysis_store,
    get_ela_service,
    get_evidence_service,
    get_fusion_service,
    get_image_service,
    get_manipulation_detector,
    get_metadata_service,
    get_noise_service,
)
from app.core.exceptions import AnalysisNotFoundError, ResourceUnavailableError
from app.schemas.analysis import AnalysisResponse
from app.schemas.common import AnalysisStatus
from app.schemas.models import ModelOutput
from app.services.ai_detector import AIDetectorService
from app.services.ela_service import ELAService
from app.services.evidence_service import EvidenceService
from app.services.fusion_service import FusionService
from app.services.image_service import ImageService
from app.services.manipulation_detector import ManipulationDetectorService
from app.services.metadata_service import MetadataService
from app.services.noise_service import NoiseService
from app.storage.analysis_store import AnalysisStore

logger = logging.getLogger(__name__)
router = APIRouter(tags=["analysis"])


def _safe_predict(detector, working_path: Path, analysis_id: str, task: str) -> ModelOutput:
    """Invoke a detector without allowing one model failure to crash the whole analysis."""
    try:
        return detector.predict(working_path, analysis_id)
    except Exception as exc:
        logger.exception("Unexpected error in %s detector for analysis_id=%s", task, analysis_id)
        return ModelOutput(
            model_name=getattr(detector, "model_name", task),
            model_version=getattr(detector, "model_version", "unknown"),
            task=task,
            status="failed",
            error=f"unexpected_detector_error: {exc}",
        )


def _serve_localization_artifact(
    analysis_id: str,
    rel_path: Optional[str],
    localization_available: bool,
    outputs_dir: Path,
    artifact_label: str,
) -> FileResponse:
    if not localization_available or not rel_path:
        raise ResourceUnavailableError(
            f"{artifact_label} is not available for this analysis.", status_code=404
        )
    base = outputs_dir.resolve()
    full_path = (base / rel_path).resolve()
    if base not in full_path.parents or not full_path.is_file():
        raise ResourceUnavailableError(
            f"{artifact_label} file could not be located.", status_code=404
        )
    return FileResponse(full_path, media_type="image/png")


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...),
    image_service: ImageService = Depends(get_image_service),
    ai_detector: AIDetectorService = Depends(get_ai_detector),
    manipulation_detector: ManipulationDetectorService = Depends(get_manipulation_detector),
    metadata_service: MetadataService = Depends(get_metadata_service),
    ela_service: ELAService = Depends(get_ela_service),
    noise_service: NoiseService = Depends(get_noise_service),
    evidence_service: EvidenceService = Depends(get_evidence_service),
    fusion_service: FusionService = Depends(get_fusion_service),
    analysis_store: AnalysisStore = Depends(get_analysis_store),
) -> AnalysisResponse:
    analysis_id = uuid4().hex
    raw_bytes = await file.read()
    prepared = image_service.ingest(analysis_id=analysis_id, filename=file.filename, data=raw_bytes)

    working_path = prepared.paths.working_path
    ai_result = _safe_predict(ai_detector, working_path, analysis_id, task="ai_generation")
    manipulation_result = _safe_predict(
        manipulation_detector, working_path, analysis_id, task="manipulation"
    )
    metadata = metadata_service.extract(working_path)
    forensics = {
        "ela": ela_service.analyze(working_path, analysis_id),
        "noise": noise_service.analyze(working_path, analysis_id),
    }
    evidence_summary = evidence_service.summarize(metadata=metadata, forensics=forensics)
    overall_assessment, fused_summary = fusion_service.fuse(
        ai_result=ai_result,
        manipulation_result=manipulation_result,
        evidence_summary=evidence_summary,
    )

    result = AnalysisResponse(
        analysis_id=analysis_id,
        status=AnalysisStatus.completed,
        overall_assessment=overall_assessment,
        image_info=prepared.info,
        ai_detection=ai_result,
        manipulation_detection=manipulation_result,
        metadata=metadata,
        forensic_analysis=forensics,
        evidence_summary=fused_summary,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    analysis_store.save(result)
    return result


@router.get("/results/{analysis_id}", response_model=AnalysisResponse)
def get_analysis_result(
    analysis_id: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
) -> AnalysisResponse:
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    return result


@router.get("/results/{analysis_id}/heatmap")
def get_analysis_heatmap(
    analysis_id: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
    manipulation_detector: ManipulationDetectorService = Depends(get_manipulation_detector),
) -> FileResponse:
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    return _serve_localization_artifact(
        analysis_id=analysis_id,
        rel_path=result.manipulation_detection.heatmap_path,
        localization_available=result.manipulation_detection.localization_available,
        outputs_dir=manipulation_detector.outputs_dir,
        artifact_label="Heatmap",
    )


@router.get("/results/{analysis_id}/mask")
def get_analysis_mask(
    analysis_id: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
    manipulation_detector: ManipulationDetectorService = Depends(get_manipulation_detector),
) -> FileResponse:
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    return _serve_localization_artifact(
        analysis_id=analysis_id,
        rel_path=result.manipulation_detection.mask_path,
        localization_available=result.manipulation_detection.localization_available,
        outputs_dir=manipulation_detector.outputs_dir,
        artifact_label="Mask",
    )


@router.get("/results/{analysis_id}/overlay")
def get_analysis_overlay(
    analysis_id: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
    manipulation_detector: ManipulationDetectorService = Depends(get_manipulation_detector),
) -> FileResponse:
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    return _serve_localization_artifact(
        analysis_id=analysis_id,
        rel_path=result.manipulation_detection.overlay_path,
        localization_available=result.manipulation_detection.localization_available,
        outputs_dir=manipulation_detector.outputs_dir,
        artifact_label="Overlay",
    )
