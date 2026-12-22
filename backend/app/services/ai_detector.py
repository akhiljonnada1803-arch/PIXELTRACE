from pathlib import Path
from app.schemas.models import ModelOutput


class AIDetectorService:
    """Adapter for Member 1's AI-generated image detector (EfficientNet-B0)."""

    model_name = "efficientnet-b0-genimage"
    model_version = "0.1.0-stub"

    def is_available(self) -> bool:
        return False

    def predict(self, image_path: Path, analysis_id: str) -> ModelOutput:
        # shortcut: Phase 1 stub until Member 1 integrates trained weights in Phase 2/3.
        return ModelOutput(
            model_name=self.model_name,
            model_version=self.model_version,
            task="ai_generation",
            status="unavailable",
            error="AI-generation detector not yet integrated.",
        )
