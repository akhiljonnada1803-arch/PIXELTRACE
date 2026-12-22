"""Example predictor interface for Member 2 (Manipulation Detection & Localization).

Copy to `models/manipulation_detector/predictor.py` and implement `_get_model` and `predict`
using your trained weights (e.g., `models/manipulation_detector/model.pt`).
"""

from pathlib import Path
import threading
from PIL import Image
import torch

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _get_model(weights_path: Path, device: str):
    key = (str(weights_path), device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        # Replace with your actual model architecture + torch.load(...)
        raise NotImplementedError("Load Member 2 model architecture and weights here.")


def predict(
    image_path: Path,
    weights_path: Path,
    analysis_id: str,
    outputs_dir: Path,
    device: str = "cpu",
) -> dict:
    model = _get_model(weights_path, device)
    with Image.open(image_path) as img:
        _rgb = img.convert("RGB")

    out_dir = outputs_dir / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save mask/heatmap PNGs to out_dir if localization is supported
    # mask_rel = f"{analysis_id}/mask.png"
    # heatmap_rel = f"{analysis_id}/heatmap.png"

    with torch.inference_mode():
        _ = model
        probability = 0.0
        label = "authentic"

    return {
        "model_name": "manipulation-localization-detector",
        "model_version": "1.0.0",
        "task": "manipulation",
        "status": "success",
        "prediction": label,
        "confidence": float(probability),
        "localization_available": False,
        "mask_path": None,
        "heatmap_path": None,
        "error": None,
    }
