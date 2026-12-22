"""Backend integration service wrapping Member 2's TruFor manipulation detector."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

from app.core.config import REPO_ROOT, settings
from app.schemas.models import ModelOutput

logger = logging.getLogger(__name__)


def _ensure_repo_root_on_path() -> None:
    """Ensure the repository root is importable so `member2.src.inference` resolves."""
    root_str = str(REPO_ROOT.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


class ManipulationDetectorService:
    """Adapter for Member 2's TruFor image manipulation & localization detector.

    Reuses `member2.src.inference.ManipulationDetectorAdapter` directly and normalizes
    output paths to be relative to `outputs_dir` for safe FastAPI file serving.
    """

    model_name = "veritas_manipulation_detector"
    model_version = "trufor-1.0.0"

    def __init__(
        self,
        outputs_dir: Optional[Path] = None,
        adapter: Optional[Any] = None,
        threshold: float = 0.5,
    ) -> None:
        self.outputs_dir = Path(outputs_dir) if outputs_dir is not None else settings.OUTPUTS_DIR
        self.threshold = threshold
        self._adapter = adapter
        self._import_error: Optional[str] = None

        if self._adapter is None:
            self._init_default_adapter()

    def _init_default_adapter(self) -> None:
        try:
            _ensure_repo_root_on_path()
            from member2.src.inference import ManipulationDetectorAdapter

            self._adapter = ManipulationDetectorAdapter(
                outputs_dir=self.outputs_dir,
                threshold=self.threshold,
            )
            self.model_name = self._adapter.model_name
            self.model_version = self._adapter.model_version
            self._import_error = None
        except Exception as exc:
            self._adapter = None
            self._import_error = f"Failed to initialize Member 2 manipulation detector: {exc}"
            logger.warning(self._import_error)

    def _to_relative_output_path(self, raw_path: Optional[str]) -> Optional[str]:
        """Convert an output file path into a POSIX path relative to `self.outputs_dir`."""
        if not raw_path:
            return None
        candidate = Path(raw_path).resolve()
        base = self.outputs_dir.resolve()
        try:
            rel = candidate.relative_to(base)
            return rel.as_posix()
        except ValueError:
            logger.warning("Output path %s is outside outputs_dir %s", candidate, base)
            return None

    def is_available(self) -> bool:
        if self._adapter is None:
            return False
        try:
            return bool(self._adapter.is_available())
        except Exception as exc:
            logger.warning("Manipulation detector availability check failed: %s", exc)
            return False

    def predict(self, image_path: Path, analysis_id: str) -> ModelOutput:
        """Run manipulation detection and localization for `analysis_id`."""
        if self._adapter is None:
            return ModelOutput(
                model_name=self.model_name,
                model_version=self.model_version,
                task="manipulation",
                status="unavailable",
                error=self._import_error or "Manipulation detector adapter is not initialized.",
            )

        if not self.is_available():
            return ModelOutput(
                model_name=self.model_name,
                model_version=self.model_version,
                task="manipulation",
                status="unavailable",
                error="TruFor pretrained weights or source files are unavailable.",
            )

        try:
            # Prefer calling detect_manipulation directly when using Member 2's adapter
            # so overlay_path is preserved alongside mask_path and heatmap_path.
            if hasattr(self._adapter, "detector"):
                _ensure_repo_root_on_path()
                from member2.src.inference import detect_manipulation

                raw = detect_manipulation(
                    image_path=Path(image_path),
                    output_dir=self.outputs_dir,
                    analysis_id=analysis_id,
                    threshold=self.threshold,
                    detector=self._adapter.detector,
                )
            else:
                raw = self._adapter.predict(image_path=Path(image_path), analysis_id=analysis_id)
        except Exception as exc:
            logger.exception("Manipulation detector prediction failed for analysis_id=%s", analysis_id)
            return ModelOutput(
                model_name=self.model_name,
                model_version=self.model_version,
                task="manipulation",
                status="failed",
                error=f"inference_error: {exc}",
            )

        mask_rel = self._to_relative_output_path(raw.get("mask_path"))
        heatmap_rel = self._to_relative_output_path(raw.get("heatmap_path"))
        overlay_rel = self._to_relative_output_path(raw.get("overlay_path"))
        loc_available = bool(
            raw.get("localization_available", False) and (mask_rel or heatmap_rel or overlay_rel)
        )

        try:
            return ModelOutput(
                model_name=str(raw.get("model_name", self.model_name)),
                model_version=str(raw.get("model_version", self.model_version)),
                task=str(raw.get("task", "manipulation")),
                status=raw.get("status", "failed"),
                prediction=raw.get("prediction"),
                confidence=raw.get("confidence"),
                processing_time_ms=max(0, int(raw.get("processing_time_ms", 0))),
                localization_available=loc_available,
                mask_path=mask_rel,
                heatmap_path=heatmap_rel,
                overlay_path=overlay_rel,
                error=raw.get("error"),
            )
        except Exception as exc:
            logger.exception("Invalid manipulation detector output for analysis_id=%s", analysis_id)
            return ModelOutput(
                model_name=self.model_name,
                model_version=self.model_version,
                task="manipulation",
                status="failed",
                error=f"output_validation_error: {exc}",
            )
