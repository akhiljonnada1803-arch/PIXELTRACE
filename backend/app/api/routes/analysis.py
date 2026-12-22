from datetime import datetime, timezone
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
from app.core.config import settings
from app.core.exceptions import AnalysisNotFoundError, ResourceUnavailableError
from app.schemas.analysis import AnalysisResponse
from app.schemas.common import AnalysisStatus
from app.services.ai_detector import AIDetectorService
from app.services.ela_service import ELAService
from app.services.evidence_service import EvidenceService
from app.services.fusion_service import FusionService
from app.services.image_service import ImageService
from app.services.manipulation_detector import ManipulationDetectorService
from app.services.metadata_service import MetadataService
from app.services.noise_service import NoiseService
from app.storage.analysis_store import AnalysisStore

router = APIRouter(tags=["analysis"])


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
    ai_result = ai_detector.predict(working_path, analysis_id)
    manipulation_result = manipulation_detector.predict(working_path, analysis_id)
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
) -> FileResponse:
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    heatmap_rel = result.manipulation_detection.heatmap_path
    if not result.manipulation_detection.localization_available or not heatmap_rel:
        raise ResourceUnavailableError("Heatmap is not available for this analysis.", status_code=404)

    heatmap_path = (settings.OUTPUTS_DIR / heatmap_rel).resolve()
    if settings.OUTPUTS_DIR.resolve() not in heatmap_path.parents or not heatmap_path.is_file():
        raise ResourceUnavailableError("Heatmap file could not be located.", status_code=404)
    return FileResponse(heatmap_path)
