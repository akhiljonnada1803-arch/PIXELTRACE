from abc import ABC, abstractmethod
import importlib.util
import inspect
from pathlib import Path
import threading
import time
from typing import Any, Optional
from app.core.security import resolve_safe_path
from app.models.schemas import ModelOutput, ModelStatusDetail


def resolve_inference_device(preferred: str = "auto") -> str:
    """Select 'cuda' when available and requested, otherwise 'cpu'."""
    pref = (preferred or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch

        if pref == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class BaseDetector(ABC):
    """Base interface for all PIXELTRACE ML detector adapters."""

    task: str
    model_name: str
    model_version: str
    expected_files: list[str]

    def __init__(self, weights_dir: Path, outputs_dir: Path, device: str = "auto") -> None:
        self.weights_dir = weights_dir
        self.outputs_dir = outputs_dir
        self.device = resolve_inference_device(device)
        self._lock = threading.Lock()
        self._loaded_predictor: Optional[Any] = None

    def _find_weight_file(self) -> Optional[Path]:
        if not self.weights_dir.exists():
            return None
        for name in self.expected_files:
            candidate = self.weights_dir / name
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        return None

    def _load_custom_predictor(self) -> Optional[Any]:
        """Thread-safe lazy loader for teammate-provided predictor.py."""
        if self._loaded_predictor is not None:
            return self._loaded_predictor
        predictor_file = self.weights_dir / "predictor.py"
        if not predictor_file.is_file():
            return None
        with self._lock:
            if self._loaded_predictor is not None:
                return self._loaded_predictor
            spec = importlib.util.spec_from_file_location(
                f"pixeltrace_predictor_{self.task}_{abs(hash(str(predictor_file)))}",
                predictor_file,
            )
            if spec is None or spec.loader is None:
                return None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._loaded_predictor = module
            return module

    def is_available(self) -> bool:
        return self._find_weight_file() is not None and (self.weights_dir / "predictor.py").is_file()

    def status_detail(self, notes: str) -> ModelStatusDetail:
        return ModelStatusDetail(
            task=self.task,
            model_name=self.model_name,
            model_version=self.model_version,
            available=self.is_available(),
            weights_dir=self.weights_dir.name,
            expected_files=self.expected_files,
            notes=notes,
        )

    def _run_predictor(
        self,
        image_path: Path,
        analysis_id: str,
        missing_error: str,
        include_outputs_dir: bool = False,
    ) -> ModelOutput:
        start = time.perf_counter()
        weight_file = self._find_weight_file()
        predictor = self._load_custom_predictor()

        if weight_file is None or predictor is None or not hasattr(predictor, "predict"):
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return ModelOutput(
                model_name=self.model_name,
                model_version=self.model_version,
                task=self.task,
                status="unavailable",
                prediction=None,
                confidence=None,
                processing_time_ms=elapsed_ms,
                localization_available=False,
                mask_path=None,
                heatmap_path=None,
                error=missing_error,
            )

        try:
            kwargs: dict[str, Any] = {
                "image_path": image_path,
                "weights_path": weight_file,
                "analysis_id": analysis_id,
            }
            if include_outputs_dir:
                kwargs["outputs_dir"] = self.outputs_dir

            sig = inspect.signature(predictor.predict)
            if "device" in sig.parameters:
                kwargs["device"] = self.device

            raw = dict(predictor.predict(**kwargs))
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            raw.setdefault("processing_time_ms", elapsed_ms)
            raw.setdefault("task", self.task)
            raw.setdefault("model_name", self.model_name)
            raw.setdefault("model_version", "1.0.0")
            raw.setdefault("status", "success")

            validated = ModelOutput.model_validate(raw)
            for rel_path in (validated.mask_path, validated.heatmap_path):
                if rel_path is not None:
                    resolved = resolve_safe_path(self.outputs_dir, rel_path)
                    if not resolved.is_file():
                        raise ValueError(f"Localization artifact '{rel_path}' does not exist under outputs/.")
            return validated
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return ModelOutput(
                model_name=self.model_name,
                model_version=self.model_version,
                task=self.task,
                status="failed",
                processing_time_ms=elapsed_ms,
                localization_available=False,
                error=f"{self.task} inference failed ({type(exc).__name__}): {exc}",
            )

    @abstractmethod
    def predict(self, image_path: Path, analysis_id: str) -> ModelOutput:
        raise NotImplementedError
