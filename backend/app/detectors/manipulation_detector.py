from pathlib import Path
from app.detectors.base import BaseDetector
from app.models.schemas import ModelOutput


class ManipulationDetector(BaseDetector):
    """Adapter for Member 2's image manipulation detection & localization model."""

    task = "manipulation"
    model_name = "manipulation-localization-detector"
    model_version = "unloaded"
    expected_files = ["model.pt", "model.pth", "manipulation.pth", "model.onnx"]

    def predict(self, image_path: Path, analysis_id: str) -> ModelOutput:
        return self._run_predictor(
            image_path=image_path,
            analysis_id=analysis_id,
            missing_error=(
                "Manipulation detector weights or predictor.py not found in models/manipulation_detector/. "
                "Waiting for Member 2 model integration."
            ),
            include_outputs_dir=True,
        )
