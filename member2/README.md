# PIXELTRACE — Member 2: Image Manipulation Detection & Localization

Modular image manipulation detection, pixel-level localization, forensic visualization, evaluation, and FastAPI-ready inference package for **PIXELTRACE – Digital Image Forensics & Authenticity Intelligence**.

## Overview

This module analyzes digital images to detect splicing, copy-move, removal, and other localized manipulations using **TruFor** (CVPR 2023, GRIP-UNINA). For every valid input image it produces:

- An image-level manipulation classification (`"authentic"` or `"manipulated"`)
- A continuous manipulation score in `[0.0, 1.0]`
- A pixel-level binary manipulation mask (`manipulation_mask.png`) aligned to the original `(W, H)`
- Structured connected modification regions with pixel bounding boxes and anomaly scores
- A colorized anomaly heatmap (`manipulation_heatmap.png`) aligned to the original `(W, H)`
- A forensic heatmap overlay on the unmodified original image (`manipulation_overlay.png`)
- TruFor's pixel-level reliability/confidence map (`manipulation_confidence.png`)
- A JSON-serializable response conforming to both the Member 2 specification and PIXELTRACE's [Shared Model Integration Contract](../docs/integration_contract.md)

## Model Research & Selection

Three leading pretrained forensic localization models were evaluated against official repositories, weight availability, licensing, hardware constraints (NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM, Python 3.13 on Windows), and pixel-level localization capability:

| Model | Repository | Official Pretrained Weights | License | Localization | Key Dependencies | Decision |
|---|---|---|---|---|---|---|
| **TruFor** (CVPR 2023) | [grip-unina/TruFor](https://github.com/grip-unina/TruFor) | Direct HTTP zip (`TruFor_weights.zip`, ~249 MB) from GRIP-UNINA server | Non-profit / academic research only (GRIP-UNINA) | Yes — pixel map + reliability map + global integrity score | PyTorch, timm, yacs, numpy, PIL, scipy | **Selected** |
| **CAT-Net** (WACV 2021 / IJCV 2022) | [mjkwon2021/CAT-Net](https://github.com/mjkwon2021/CAT-Net) | Google Drive / Baidu (`CAT_full_v2.pth.tar`, `DCT_djpeg.pth.tar`, `hrnetv2_w48`) | Code: Apache 2.0; Weights: CC-BY 4.0 | Yes — pixel map | PyTorch, **jpegio** (native C++ lib, hard on Windows Py 3.13) | Alternative |
| **MVSS-Net** (ICCV 2021 / TPAMI 2022) | [dong03/MVSS-Net](https://github.com/dong03/MVSS-Net) | Google Drive / Baidu (`mvssnet_casia.pt`, `mvssnet_defacto.pt`) | No explicit license file (all rights reserved) | Yes — pixel map + edge branch | Legacy Python 3.6, CUDA 10.1, `nvidia-apex` | Rejected (legacy stack) |

### Selection Justification

**TruFor** was selected because it provides:
1. Direct, official, automated pretrained weight access from GRIP-UNINA without manual Google Drive/Baidu requests.
2. Dual-stream **RGB + Noiseprint++** fusion with a SegFormer (`mit_b2`) CMX transformer encoder, giving strong generalization across splicing, copy-move, and non-JPEG edits (PNG/TIFF/WEBP).
3. Native outputs for **global detection**, **pixel localization**, and **pixel reliability/confidence** in a single forward pass.
4. Clean PyTorch architecture with no `jpegio` or `nvidia-apex` compilation blockers on Windows Python 3.13.
5. Fits comfortably on a 4 GB VRAM GPU (with automatic aspect-preserving resize and CPU fallback on OOM).

> **No performance numbers are fabricated in this README.** Published benchmark figures belong to the original papers; local evaluation numbers are generated only when `src/evaluation.py` is run on real labeled datasets with ground-truth masks.

## Architecture

```text
Input Image (RGB, arbitrary W×H)
        │
        ▼
[preprocessing.py] Validation, EXIF transpose, RGB conversion, optional aspect-preserving resize
        │
        ▼
[TruFor (detconfcmx)]
   ├── RGB Branch (SegFormer MiT-B2)
   ├── Noiseprint++ Branch (learned camera/compression noise fingerprint)
   ├── CMX Cross-Modal Transformer Fusion + MLP Decoder
   ├── Anomaly Localization Head  ──▶ softmax prob map (H×W)
   ├── Confidence / Reliability Head ─▶ sigmoid conf map (H×W)
   └── Detection Head (confpool)  ──▶ global manipulation score ∈ [0, 1]
        │
        ▼
[localization.py] Align maps back to exact original (W×H) + save PNG artifacts:
   - manipulation_mask.png       (binary 0/255)
   - manipulation_heatmap.png    (JET colormap)
   - manipulation_overlay.png    (blended on unmodified source)
   - manipulation_confidence.png (reliability map)
```

## Directory Structure

```text
member2/
├── model/
│   ├── TruFor_repo/              # Official grip-unina/TruFor source
│   └── weights/
│       └── trufor.pth.tar        # Verified official checkpoint
├── datasets/                     # Place CASIA 2.0 / COVERAGE / Columbia here
├── outputs/                      # Per-image localization PNGs
├── results/                      # Evaluation metrics.json, reports, plots, sample panels
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # Validation, EXIF normalization, resizing, tensor prep
│   ├── localization.py           # Mask, heatmap, overlay & confidence map generation
│   ├── visualization.py          # Confusion matrix, score distribution & multi-panel plots
│   ├── dataset.py                # Dataset discovery, mask pairing, splits & stats
│   ├── inference.py              # detect_manipulation() & ManipulationDetectorAdapter
│   └── evaluation.py             # Automated detection & localization metrics
├── tests/
│   ├── test_inference.py
│   └── test_localization.py
├── requirements.txt
└── README.md
```

## Installation

From the repository root (`d:\Projects\pixeltrace`):

```powershell
# 1. Create and activate virtual environment
python -m venv member2\.venv
member2\.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CUDA 12.6 for NVIDIA GPUs; omit --index-url for CPU-only)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. Install Member 2 dependencies
pip install -r member2\requirements.txt

# 4. Clone official TruFor source (if not already present)
git clone --depth 1 https://github.com/grip-unina/TruFor.git member2\model\TruFor_repo

# 5. Download official TruFor pretrained weights
Invoke-WebRequest -Uri "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip" -OutFile "member2\model\TruFor_weights.zip" -UseBasicParsing
Expand-Archive -Path "member2\model\TruFor_weights.zip" -DestinationPath "member2\model" -Force
```

The detector automatically searches for `trufor.pth.tar` in:
- `member2/model/weights/trufor.pth.tar`
- `member2/model/trufor.pth.tar`
- `member2/model/TruFor_weights/weights/trufor.pth.tar`
- `models/manipulation_detector/trufor.pth.tar`

## Dataset Preparation

Place legally obtained public forensic datasets under `member2/datasets/`:

- **CASIA 2.0**: `Au/`, `Tp/`, and ground-truth masks in `Gt/` or `CASIA 2 Groundtruth/`
- **COVERAGE**: `image/` (`*t.tif` = tampered) and `mask/` (`*forged.tif`)
- **Columbia Image Splicing Dataset**: `4cam_auth/`, `4cam_splc/`, `edgemask/`
- **Generic layout**: `authentic/`, `tampered/`, `masks/`

Generate validated manifests, deterministic stratified splits, and statistics in Python:

```python
from pathlib import Path
from member2.src.dataset import (
    discover_dataset,
    stratified_split,
    compute_dataset_statistics,
    save_manifest,
)

records = discover_dataset(Path("member2/datasets/CASIA2"), dataset_name="casia2")
records = stratified_split(records, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)
stats = compute_dataset_statistics(records)
save_manifest(records, Path("member2/datasets/manifests"), prefix="casia2")
print(stats)
```

> Do not download restricted datasets or bypass access controls. Synthetic fixtures generated by `generate_synthetic_smoke_dataset()` are strictly for automated unit tests and smoke checks—never report metrics on synthetic images as real forensic accuracy.

## Inference & Localization

### CLI

```powershell
member2\.venv\Scripts\python.exe -m member2.src.inference path\to\image.jpg --output-dir member2\outputs --analysis-id sample_001
```

### Python

```python
from member2.src.inference import detect_manipulation

result = detect_manipulation(
    image_path="path/to/image.jpg",
    output_dir="member2/outputs",
    analysis_id="sample_001",
)
print(result)
```

Example response shape (values illustrative):

```json
{
  "model_name": "pixeltrace_manipulation_detector",
  "model_version": "trufor-1.0.0",
  "task": "manipulation",
  "status": "success",
  "prediction": "manipulated",
  "confidence": 0.881234,
  "localization_available": true,
  "modification_regions": [
    {"x_min": 120, "y_min": 80, "x_max": 340, "y_max": 260, "area_pixels": 28000,
     "area_ratio": 0.0356, "mean_score": 0.87}
  ],
  "mask_path": "member2/outputs/sample_001/manipulation_mask.png",
  "heatmap_path": "member2/outputs/sample_001/manipulation_heatmap.png",
  "overlay_path": "member2/outputs/sample_001/manipulation_overlay.png",
  "confidence_map_path": "member2/outputs/sample_001/manipulation_confidence.png",
  "processing_time_ms": 412,
  "error": null,
  "metadata": {
    "original_width": 1024,
    "original_height": 768,
    "original_format": "JPEG",
    "device": "cuda:0",
    "was_resized_for_inference": false,
    "decision_threshold": 0.5,
    "mask_threshold": 0.5
  }
}
```

Region boxes use half-open pixel coordinates (`x_min`, `y_min`, `x_max`, `y_max`) in the
original image dimensions. They are derived from connected components of the thresholded
pixel anomaly map; the mask and heatmap remain available for precise pixel-level inspection.

## Evaluation

Evaluate on a real dataset directory or a JSON manifest (`--split test` ensures evaluation uses only the held-out test split):

```powershell
member2\.venv\Scripts\python.exe -m member2.src.evaluation `
  --manifest member2\datasets\manifests\casia2_manifest.json `
  --split test `
  --results-dir member2\results\casia2_test
```

Generated artifacts:
- `metrics.json` — Detection (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix) and Localization (Mean IoU, Mean Dice, Pixel Precision, Pixel Recall) metrics plus per-sample records.
- `evaluation_report.txt` — Human-readable forensic evaluation summary.
- `confusion_matrix.png` — Visual confusion matrix.
- `score_distribution.png` — Histogram of authentic vs. manipulated scores.
- `samples/*_panel.png` — Side-by-side panels (Original | Ground Truth | Heatmap | Overlay | Predicted Mask).

## FastAPI Integration (for Member 3)

Member 2 exposes `ManipulationDetectorAdapter` matching `backend/app/services/manipulation_detector.py` and `docs/integration_contract.md`:

```python
from pathlib import Path
from app.schemas.models import ModelOutput
from member2.src.inference import ManipulationDetectorAdapter

class ManipulationDetectorService:
    def __init__(self) -> None:
        self._adapter = ManipulationDetectorAdapter(outputs_dir=Path("outputs"))

    def is_available(self) -> bool:
        return self._adapter.is_available()

    def predict(self, image_path: Path, analysis_id: str) -> ModelOutput:
        payload = self._adapter.predict(image_path=image_path, analysis_id=analysis_id)
        return ModelOutput(**payload)
```

Weights are loaded lazily once per process (thread-safe singleton), never per request. Invalid images and missing weights return structured errors with `status="failed"` or `status="unavailable"` and `confidence=None`—scores are never fabricated.

## Automated Tests

```powershell
member2\.venv\Scripts\python.exe -m pytest member2\tests -v
```

Note: The existing Phase 1 backend foundation tests (`backend/tests/test_foundation.py`) were intentionally left untouched.

## Known Limitations

- **License**: TruFor code and pretrained weights are strictly for **non-profit, academic, and informational use** (GRIP-UNINA). For commercial deployment, consider swapping in CAT-Net (Apache 2.0 / CC-BY 4.0) behind the same adapter interface.
- **VRAM / Resolution**: On 4 GB GPUs (e.g., RTX 3050 Laptop), images larger than 1024 px on their longest side are aspect-preservingly resized before inference and maps are bilinearly upsampled back to the exact original `(W, H)`. Very tiny manipulated regions may lose sharpness when downscaled.
- **Global AI-generated images**: TruFor specializes in **local manipulation/tampering** (splicing, copy-move, removal). Purely text-to-image generated images should be handled by Member 1's AI detector.
- **Heavily recompressed / resized social media images**: Heavy JPEG recompression or aggressive resizing attenuates Noiseprint++ cues and can reduce localization confidence.
