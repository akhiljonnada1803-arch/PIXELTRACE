from pathlib import Path
from typing import Any


class NoiseService:
    """Performs basic noise and compression artifact inspection (Phase 4)."""

    def analyze(self, image_path: Path, analysis_id: str) -> dict[str, Any]:
        return {"status": "unavailable", "reason": "Noise analysis scheduled for Phase 4."}
