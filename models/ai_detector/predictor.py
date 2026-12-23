"""PIXELTRACE AI-Generated Image Detector — OpenFake SwinV2-base (T=2.0).

Primary model: `bendavidsteel/openfake-swinv2-base` (`models/ai_detector/openfake_swinv2/`),
the Complex Data Lab OpenFake SwinV2-base detector (CC-BY-NC-4.0, non-commercial research use).
Uses the official inference temperature T=2.0: `p_fake = softmax(logits / 2.0)[1]`.

Fallbacks (only if `openfake_swinv2` weights are absent):
1. Frozen `SigLIP2` UnivFD linear probe (`models/ai_detector/siglip2/` + `siglip2_probe/probe_head.npz`).
2. `Organika/sdxl-detector` (`models/ai_detector/model.safetensors`).
"""

from pathlib import Path
import threading
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForImageClassification

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], tuple[AutoImageProcessor, AutoModelForImageClassification]] = {}
_PROBE_CACHE: dict[str, tuple[np.ndarray, float]] = {}

_OPENFAKE_TEMPERATURE = 2.0


def _get_model(weights_dir: Path, device: str):
    key = (str(weights_dir.resolve()), device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        processor = AutoImageProcessor.from_pretrained(str(weights_dir), local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(str(weights_dir), local_files_only=True)
        model.to(device)
        model.eval()
        _MODEL_CACHE[key] = (processor, model)
        return processor, model


def _get_probe(probe_path: Path) -> tuple[np.ndarray, float]:
    key = str(probe_path.resolve())
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    with _MODEL_LOCK:
        if key in _PROBE_CACHE:
            return _PROBE_CACHE[key]
        data = np.load(probe_path)
        wb = (data["weight"].astype(np.float32), float(data["bias"][0]))
        _PROBE_CACHE[key] = wb
        return wb


def predict(image_path: Path, weights_path: Path, analysis_id: str, device: str = "cpu") -> dict:
    base_dir = (
        weights_path.parent.parent
        if weights_path.parent.name in {"openfake_swinv2", "siglip2", "siglip2_probe"}
        else weights_path.parent
    )
    openfake_dir = base_dir / "openfake_swinv2"
    siglip2_dir = base_dir / "siglip2"
    probe_path = base_dir / "siglip2_probe" / "probe_head.npz"

    with Image.open(image_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.load()

    if (openfake_dir / "model.safetensors").is_file():
        processor, model = _get_model(openfake_dir, device)
        inputs = processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
            probs = torch.softmax(logits / _OPENFAKE_TEMPERATURE, dim=-1)[0]
        # Label 0 = real, Label 1 = fake (AI-generated)
        prob_ai = float(probs[1].item())
        if prob_ai >= 0.5:
            pred = "ai_generated"
            conf = round(prob_ai, 6)
        else:
            pred = "real"
            conf = round(1.0 - prob_ai, 6)
        model_name = "openfake-swinv2-base"
        model_version = "openfake-t2.0"
    elif probe_path.is_file() and (siglip2_dir / "model.safetensors").is_file():
        processor, model = _get_model(siglip2_dir, device)
        w, b = _get_probe(probe_path)

        inp = processor(images=rgb, return_tensors="pt")["pixel_values"].to(device)
        with torch.inference_mode():
            emb = F.normalize(model.vision_model(pixel_values=inp).pooler_output.float(), dim=-1).cpu().numpy()[0]

        prob_ai = float(1.0 / (1.0 + np.exp(-(emb @ w + b))))
        if prob_ai >= 0.5:
            pred = "ai_generated"
            conf = round(prob_ai, 6)
        else:
            pred = "real"
            conf = round(1.0 - prob_ai, 6)
        model_name = "siglip2-univfd-probe"
        model_version = "wildfake-v1"
    else:
        processor, model = _get_model(base_dir, device)
        inputs = processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
        pred_idx = int(torch.argmax(probs).item())
        conf = round(float(probs[pred_idx].item()), 6)
        raw_lbl = str(model.config.id2label.get(pred_idx, str(pred_idx))).strip().lower()
        pred = "ai_generated" if raw_lbl in {"artificial", "ai", "fake"} else "real"
        model_name = "swin-sdxl-ai-detector"
        model_version = "organika-v1"

    return {
        "model_name": model_name,
        "model_version": model_version,
        "task": "ai_generation",
        "status": "success",
        "prediction": pred,
        "confidence": conf,
        "localization_available": False,
        "mask_path": None,
        "heatmap_path": None,
        "error": None,
    }
