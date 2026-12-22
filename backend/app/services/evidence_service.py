from typing import Any


class EvidenceService:
    """Collects and normalizes forensic evidence items for fusion."""

    def summarize(
        self,
        metadata: dict[str, Any],
        forensics: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "observed_indicators": [],
            "metadata_available": metadata.get("status") == "success",
            "forensics_available": any(v.get("status") == "success" for v in forensics.values() if isinstance(v, dict)),
        }
