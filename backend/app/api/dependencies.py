from functools import lru_cache
from app.core.config import settings
from app.services.ai_detector import AIDetectorService
from app.services.ela_service import ELAService
from app.services.evidence_service import EvidenceService
from app.services.fusion_service import FusionService
from app.services.image_service import ImageService
from app.services.manipulation_detector import ManipulationDetectorService
from app.services.metadata_service import MetadataService
from app.services.noise_service import NoiseService
from app.services.report_service import ReportService
from app.storage.analysis_store import AnalysisStore
from app.storage.file_store import FileStore


@lru_cache
def get_file_store() -> FileStore:
    return FileStore(settings.DATA_DIR)


@lru_cache
def get_analysis_store() -> AnalysisStore:
    return AnalysisStore(settings.db_path)


@lru_cache
def get_image_service() -> ImageService:
    return ImageService(settings=settings, file_store=get_file_store())


@lru_cache
def get_ai_detector() -> AIDetectorService:
    return AIDetectorService()


@lru_cache
def get_manipulation_detector() -> ManipulationDetectorService:
    return ManipulationDetectorService(outputs_dir=settings.OUTPUTS_DIR)


@lru_cache
def get_metadata_service() -> MetadataService:
    return MetadataService()


@lru_cache
def get_ela_service() -> ELAService:
    return ELAService()


@lru_cache
def get_noise_service() -> NoiseService:
    return NoiseService()


@lru_cache
def get_evidence_service() -> EvidenceService:
    return EvidenceService()


@lru_cache
def get_fusion_service() -> FusionService:
    return FusionService()


@lru_cache
def get_report_service() -> ReportService:
    return ReportService()
