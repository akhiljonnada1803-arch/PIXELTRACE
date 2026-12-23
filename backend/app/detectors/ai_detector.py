from pathlib import Path
from app.detectors.base import BaseDetector
from app.models.schemas import ModelOutput


class AIDetector(BaseDetector):
    """Adapter for Member 1's AI-generated image detector (e.g., EfficientNet-B0)."""

    task = "ai_generation"
    model_name = "ai-generation-detector"
    model_version = "unloaded"
    expected_files = [
        "openfake_swinv2/model.safetensors",
        "model.safetensors",
        "pytorch_model.bin",
        "model.pt",
        "model.pth",
        "efficientnet_b0.pth",
        "model.onnx",
    ]

    def predict(self, image_path: Path, analysis_id: str) -> ModelOutput:
        return self._run_predictor(
            image_path=image_path,
            analysis_id=analysis_id,
            missing_error=(
                "AI-generation detector weights or predictor.py not found in models/ai_detector/. "
                "Waiting for Member 1 model integration."
            ),
            include_outputs_dir=False,
        )
