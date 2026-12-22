from pathlib import Path
from typing import Any


class MetadataService:
    """Extracts EXIF and container metadata (Phase 4)."""

    def extract(self, image_path: Path) -> dict[str, Any]:
        return {"status": "unavailable", "reason": "Metadata extraction scheduled for Phase 4."}
