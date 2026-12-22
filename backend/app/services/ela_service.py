from pathlib import Path
from typing import Any


class ELAService:
    """Performs Error Level Analysis (Phase 4)."""

    def analyze(self, image_path: Path, analysis_id: str) -> dict[str, Any]:
        return {"status": "unavailable", "reason": "ELA analysis scheduled for Phase 4."}
