from pathlib import Path
from app.schemas.models import ModelOutput


class ManipulationDetectorService:
    """Adapter for Member 2's image manipulation & localization detector."""

    model_name = "manipulation-detector"
    model_version = "0.1.0-stub"

    def is_available(self) -> bool:
        return False

    def predict(self, image_path: Path, analysis_id: str) -> ModelOutput:
        # shortcut: Phase 1 stub until Member 2 integrates manipulation model in Phase 2/3.
        return ModelOutput(
            model_name=self.model_name,
            model_version=self.model_version,
            task="manipulation",
            status="unavailable",
            error="Manipulation detector not yet integrated.",
        )
