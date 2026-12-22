from pathlib import Path
from app.detectors.ai_detector import AIDetector
from app.detectors.manipulation_detector import ManipulationDetector
from app.models.schemas import ModelOutput, ModelsStatusResponse


class ModelService:
    """Orchestrates AI-generation and manipulation detection models independently."""

    def __init__(self, ai_detector: AIDetector, manipulation_detector: ManipulationDetector) -> None:
        self.ai_detector = ai_detector
        self.manipulation_detector = manipulation_detector

    def run_all(self, image_path: Path, analysis_id: str) -> tuple[ModelOutput, ModelOutput]:
        ai_result = self.ai_detector.predict(image_path=image_path, analysis_id=analysis_id)
        manipulation_result = self.manipulation_detector.predict(image_path=image_path, analysis_id=analysis_id)
        return ai_result, manipulation_result

    def get_status(self) -> ModelsStatusResponse:
        return ModelsStatusResponse(
            ai_detector=self.ai_detector.status_detail(
                notes="Place Member 1 weights and predictor.py in models/ai_detector/ to enable inference."
            ),
            manipulation_detector=self.manipulation_detector.status_detail(
                notes="Place Member 2 weights and predictor.py in models/manipulation_detector/ to enable inference and localization."
            ),
        )
