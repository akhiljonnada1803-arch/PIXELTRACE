# PIXELTRACE Member 2 — TruFor Fine-Tuning Pipeline

Reproducible, memory-efficient fine-tuning pipeline built directly on the official **GRIP-UNINA TruFor** (`detconfcmx`) architecture and training objectives (`TruFor_repo/TruFor_train_test/lib/core/criterion*.py`).

## Hardware Profile

Designed around the verified local machine:
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (**4.0 GB VRAM**)
- **Python**: `3.13.10`
- **PyTorch**: `2.14.1+cu126` (CUDA enabled)

Memory optimizations enabled by default in `config.yaml`:
- Patch-based training (`patch_size: 256`)
- Micro-batch size `1` with gradient accumulation (`grad_accumulation_steps: 4`, effective batch size `4`)
- Automatic Mixed Precision (`AMP FP16`) on CUDA
- Head-only initial fine-tuning (`dncnn` + `backbone` frozen) with optional staged backbone unfreezing (`unfreeze_backbone_at_epoch`)
- Frozen `BatchNorm2d` running stats for `batch_size: 1` stability
- Graceful CUDA OOM error reporting

## Architecture & Official Training Objectives

From `TruFor_repo/TruFor_train_test/lib/models/cmx/builder_np_conf.py` and `lib/core/criterion*.py`:

| Component | Module Name | Role | Default Freeze State |
|---|---|---|---|
| Noiseprint++ | `dncnn` | Camera/compression noise fingerprint | Frozen (`FIX_MODULES: ['NP++']`) |
| Dual SegFormer CMX | `backbone` | RGB + NP++ cross-modal fusion encoder (`mit_b2`) | Frozen initially (optional unfreeze) |
| Localization Head | `decode_head` | 2-class pixel anomaly map (`MLPDecoder`) | Trainable |
| Confidence Head | `decode_head_conf` | 1-channel reliability map (`MLPDecoder`) | Trainable |
| Detection Head | `detection` | `confpool` MLP global manipulation score | Trainable |

Losses:
- **Localization (`loc_weight: 1.0`)**: `0.3 * WeightedCrossEntropy([0.5, 2.5]) + 0.7 * BinaryDiceLoss`
- **Confidence (`conf_weight: 1.0`)**: `MSE` between `sigmoid(conf)` and boundary-safe True Class Probability (erode=15, dilate=11)
- **Detection (`det_weight: 0.5`)**: Class-weighted `BCEWithLogitsLoss` on `target_det = (nonzero(mask > 0) > 3)`

> **Note**: The original official checkpoint `member2/model/weights/trufor.pth.tar` is **strictly read-only** and is never overwritten.

## Dataset Preparation

Place legally obtained public datasets under `member2/datasets/`:
- **CASIA 2.0**: `Au/`, `Tp/`, `Gt/` (or `CASIA 2 Groundtruth/`)
- **COVERAGE**: `image/`, `mask/`
- **Columbia Image Splicing Dataset**: `4cam_auth/`, `4cam_splc/`, `edgemask/`

Run source-group stratified splitting (keeps source images and their manipulated derivatives inside the same split to prevent leakage):

```powershell
member2\.venv\Scripts\python.exe -m member2.training.prepare_dataset --datasets-root member2\datasets
```

## Training Commands

### Start Fine-Tuning
```powershell
member2\.venv\Scripts\python.exe -m member2.training.train --config member2\training\config.yaml
```

### Resume Interrupted Training
```powershell
member2\.venv\Scripts\python.exe -m member2.training.train --config member2\training\config.yaml --resume
```

### Evaluate & Compare (Pretrained vs. Fine-Tuned on Held-Out Test Set)
```powershell
member2\.venv\Scripts\python.exe -m member2.training.evaluate `
  --checkpoint member2\model\checkpoints\best_model.pth `
  --pretrained member2\model\weights\trufor.pth.tar `
  --test-manifest member2\datasets\manifests\test_manifest.json
```

## Checkpoint & Log Artifacts

- `member2/model/checkpoints/`
  - `best_model.pth` — best model according to `monitor_metric`
  - `last_checkpoint.pth` — full state for exact resume (model, optimizer, scheduler, scaler, epoch, RNG states)
  - `training_config.yaml` — exact config snapshot
  - `training_history.json` — per-epoch metrics
- `member2/training/logs/`
  - `training_loss.png`
  - `validation_loss.png`
  - `detection_metrics.png`
  - `localization_metrics.png`
- `member2/results/training_comparison.json` — side-by-side pretrained vs. fine-tuned metrics and absolute differences

## Selecting Pretrained vs. Fine-Tuned Model at Inference

Both `TruForDetector` and the backend `ManipulationDetectorService` support selecting the checkpoint without changing the API contract:

- **Default (original pretrained)**: `model_mode="pretrained"` (or unset `PIXELTRACE_TRUFOR_MODE`)
- **Fine-tuned checkpoint**: set `PIXELTRACE_TRUFOR_MODE=finetuned` (or pass `weights_path="member2/model/checkpoints/best_model.pth"`). If the fine-tuned checkpoint is absent, the detector safely falls back to the original pretrained checkpoint.

## Deviations from Official TruFor Training

1. Official TruFor used two separate phases (`trufor_ph2.yaml` for loc, `trufor_ph3.yaml` for conf+det) with `batch_size=18` and SGD `lr=0.005` on multi-GPU servers. This pipeline combines the exact same three official losses with configurable weights using `AdamW`, `patch_size=256`, `batch_size=1`, gradient accumulation, and AMP FP16 so fine-tuning runs on a single 4 GB laptop GPU.
2. `BatchNorm2d` layers are locked in `.eval()` mode when `batch_size=1` to avoid unstable running statistics.

## License Notice

Official TruFor code and pretrained weights (`trufor.pth.tar`) are copyright **GRIP-UNINA** and restricted strictly to **non-profit, academic, and informational research use**. Do not redistribute or commercially deploy modified weights without authorization from the authors.
