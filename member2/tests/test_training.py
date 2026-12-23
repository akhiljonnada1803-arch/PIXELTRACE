"""Automated tests for PIXELTRACE Member 2 TruFor fine-tuning pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER2_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2.src.dataset import discover_dataset, generate_synthetic_smoke_dataset, save_manifest
from member2.src.inference import TruForDetector, detect_manipulation
from member2.training.dataset import TruForManipulationDataset
from member2.training.evaluate import compare_checkpoints
from member2.training.losses import TruForCombinedLoss
from member2.training.prepare_dataset import group_stratified_split, infer_source_group_id
from member2.training.train import (
    apply_freeze_policy,
    build_trufor_model,
    resolve_device,
    train,
)


PRETRAINED_PATH = MEMBER2_ROOT / "model" / "weights" / "trufor.pth.tar"
TRUFOR_SRC_DIR = MEMBER2_ROOT / "model" / "TruFor_repo" / "test_docker" / "src"


def _make_smoke_manifests(root: Path, count_per_class: int = 3) -> dict[str, Path]:
    ds_dir = generate_synthetic_smoke_dataset(root / "smoke_ds", count_per_class=count_per_class, seed=11)
    records = discover_dataset(ds_dir, dataset_name="smoke_test_only")
    split_records = group_stratified_split(records, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=11)
    manifests_dir = root / "manifests"
    out: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        subset = [r for r in split_records if r.split == split] or split_records[:2]
        json_p, _ = save_manifest(subset, manifests_dir, prefix=split)
        out[split] = json_p
    return out


def test_dataset_loading_and_synchronized_alignment(tmp_path: Path) -> None:
    manifests = _make_smoke_manifests(tmp_path, count_per_class=2)
    ds = TruForManipulationDataset.from_manifest(
        manifests["train"],
        patch_size=128,
        augment=True,
        aug_cfg={"horizontal_flip_prob": 1.0, "vertical_flip_prob": 0.0, "rotate90_prob": 0.0, "jpeg_compression_prob": 0.0},
    )
    assert len(ds) >= 1
    item = ds[0]
    assert item["image"].shape == (3, 128, 128)
    assert item["mask"].shape == (128, 128)
    assert item["image"].dtype == torch.float32
    assert item["mask"].dtype == torch.int64
    assert 0.0 <= float(item["image"].min()) and float(item["image"].max()) <= 1.0
    unique_vals = set(item["mask"].unique().tolist())
    assert unique_vals.issubset({-1, 0, 1})


def test_validation_preserves_aspect_and_pads_without_256_resize(tmp_path: Path) -> None:
    from member2.src.dataset import DatasetRecord

    img_path = tmp_path / "rect.png"
    mask_path = tmp_path / "rect_mask.png"
    Image.new("RGB", (165, 100), color=(100, 140, 180)).save(img_path)
    Image.new("L", (165, 100), color=255).save(mask_path)

    rec = DatasetRecord(
        sample_id="rect_01",
        image_path=str(img_path),
        mask_path=str(mask_path),
        label=1,
        label_name="manipulated",
        dataset_name="synthetic_aspect_test",
    )
    ds = TruForManipulationDataset([rec], patch_size=256, augment=False, val_max_side=1024, ignore_label=-1)
    item = ds[0]
    # 165x100 -> padded to next multiple of 16: 176x112 (NOT resized to 256x256)
    assert item["image"].shape == (3, 112, 176)
    assert item["mask"].shape == (112, 176)
    # Interior (0:100, 0:165) is 1; padded border is -1 (ignore_label)
    assert int(item["mask"][50, 80]) == 1
    assert int(item["mask"][105, 170]) == -1


def test_missing_or_corrupt_mask_raises_validation_error(tmp_path: Path) -> None:
    from member2.src.dataset import DatasetRecord
    from member2.src.preprocessing import ImageValidationError

    img_path = tmp_path / "img.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img_path)

    bad_rec = DatasetRecord(
        sample_id="bad_mask_01",
        image_path=str(img_path),
        mask_path=str(tmp_path / "does_not_exist.png"),
        label=1,
        label_name="manipulated",
        dataset_name="synthetic_test",
    )
    ds = TruForManipulationDataset([bad_rec], augment=False)
    with pytest.raises(ImageValidationError):
        _ = ds[0]


def test_source_group_leakage_prevention(tmp_path: Path) -> None:
    ds_dir = generate_synthetic_smoke_dataset(tmp_path / "grp", count_per_class=4, seed=5)
    recs = discover_dataset(ds_dir, dataset_name="smoke_group_test")
    assert len(recs) == 8

    # Verify COVERAGE pairing rule strips trailing 't' from tampered images
    from member2.src.dataset import DatasetRecord

    cov_auth = DatasetRecord(sample_id="c1", image_path="coverage/image/12.tif", label=0, label_name="authentic", dataset_name="coverage")
    cov_tamp = DatasetRecord(sample_id="c2", image_path="coverage/image/12t.tif", label=1, label_name="manipulated", dataset_name="coverage")
    assert infer_source_group_id(cov_auth) == infer_source_group_id(cov_tamp)

    split_recs = group_stratified_split(recs, seed=5)
    assert len(split_recs) == len(recs)
    assert all(r.split in {"train", "val", "test"} for r in split_recs)


def test_combined_trufor_loss_forward_and_backward() -> None:
    criterion = TruForCombinedLoss(loc_weight=1.0, conf_weight=1.0, det_weight=0.5)
    pred = torch.randn(2, 2, 64, 64, requires_grad=True)
    conf = torch.randn(2, 1, 64, 64, requires_grad=True)
    det = torch.randn(2, 1, requires_grad=True)
    target = torch.zeros(2, 64, 64, dtype=torch.long)
    target[1, 16:48, 16:48] = 1

    loss, breakdown = criterion(pred, conf, det, target)
    assert torch.isfinite(loss)
    assert breakdown["loc"] > 0.0
    assert breakdown["conf"] >= 0.0
    assert breakdown["det"] > 0.0
    loss.backward()
    assert pred.grad is not None and torch.any(pred.grad != 0)
    assert conf.grad is not None
    assert det.grad is not None


def test_gpu_training_update_resume_eval_and_finetuned_inference(tmp_path: Path) -> None:
    if not PRETRAINED_PATH.is_file():
        pytest.skip("Official TruFor pretrained checkpoint not present.")

    device = resolve_device("auto")
    manifests = _make_smoke_manifests(tmp_path, count_per_class=2)
    ckpt_dir = tmp_path / "checkpoints"
    log_dir = tmp_path / "logs"
    results_dir = tmp_path / "results"

    # Snapshot original pretrained weight checksum-like tensor to verify it is never modified
    orig_mtime = PRETRAINED_PATH.stat().st_mtime

    # 1. Verify freeze policy & single parameter update on real TruFor model
    model = build_trufor_model(PRETRAINED_PATH, TRUFOR_SRC_DIR, device)
    stats = apply_freeze_policy(model, ["dncnn", "backbone"], freeze_bn_on_small_batch=True)
    assert stats["trainable_params"] > 0 and stats["frozen_params"] > 0

    head_param = next(model.decode_head.parameters())
    frozen_param = next(model.dncnn.parameters())
    head_before = head_param.detach().clone()
    frozen_before = frozen_param.detach().clone()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    crit = TruForCombinedLoss().to(device)
    ds = TruForManipulationDataset.from_manifest(manifests["train"], patch_size=128, augment=False)
    sample = ds[0]
    img = sample["image"].unsqueeze(0).to(device)
    msk = sample["mask"].unsqueeze(0).to(device)

    pred, conf, det, _ = model(img)
    loss, _ = crit(pred, conf, det, msk)
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    opt.step()

    assert not torch.equal(head_param.detach(), head_before), "Trainable head parameter did not update!"
    assert torch.equal(frozen_param.detach(), frozen_before), "Frozen dncnn parameter unexpectedly changed!"
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Run 1-epoch training, then resume to epoch 2
    cfg = {
        "seed": 42,
        "device": "auto",
        "paths": {
            "pretrained_weights": str(PRETRAINED_PATH),
            "trufor_src_dir": str(TRUFOR_SRC_DIR),
            "train_manifest": str(manifests["train"]),
            "val_manifest": str(manifests["val"]),
            "checkpoint_dir": str(ckpt_dir),
            "log_dir": str(log_dir),
            "results_dir": str(results_dir),
        },
        "data": {
            "patch_size": 128,
            "batch_size": 1,
            "num_workers": 0,
            "pin_memory": False,
            "ignore_label": -1,
            "augment": {
                "horizontal_flip_prob": 0.5,
                "vertical_flip_prob": 0.2,
                "rotate90_prob": 0.5,
                "jpeg_compression_prob": 0.2,
                "jpeg_quality_min": 75,
                "jpeg_quality_max": 95,
            },
        },
        "model": {
            "freeze_modules": ["dncnn", "backbone"],
            "unfreeze_backbone_at_epoch": None,
            "freeze_batchnorm_on_small_batch": True,
        },
        "loss": {
            "loc_weight": 1.0,
            "conf_weight": 1.0,
            "det_weight": 0.5,
            "class_weights": [0.5, 2.5],
        },
        "training": {
            "epochs": 1,
            "optimizer": "adamw",
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "grad_accumulation_steps": 2,
            "max_grad_norm": 1.0,
            "mixed_precision": True,
            "scheduler": "cosine",
            "early_stopping_patience": 3,
            "monitor_metric": "val_loss",
            "save_every_epoch": True,
        },
    }

    s1 = train(cfg, resume=False)
    assert s1["epochs_completed"] == 1
    assert (ckpt_dir / "best_model.pth").is_file()
    assert (ckpt_dir / "last_checkpoint.pth").is_file()
    assert (ckpt_dir / "training_config.yaml").is_file()
    assert (ckpt_dir / "training_history.json").is_file()
    for plot_name in ("training_loss.png", "validation_loss.png", "detection_metrics.png", "localization_metrics.png"):
        assert (log_dir / plot_name).is_file()

    # Resume for epoch 2
    cfg["training"]["epochs"] = 2
    s2 = train(cfg, resume=True)
    assert s2["epochs_completed"] == 2
    history = json.loads((ckpt_dir / "training_history.json").read_text(encoding="utf-8"))
    assert [h["epoch"] for h in history] == [1, 2]

    # 3. Verify fine-tuned checkpoint works for inference + localization
    det_fine = TruForDetector(weights_path=ckpt_dir / "best_model.pth")
    assert det_fine.is_available() is True
    test_img_path = Path(ds[0]["image_path"])
    inf_res = detect_manipulation(test_img_path, output_dir=tmp_path / "inf_out", analysis_id="ft_test", detector=det_fine)
    assert inf_res["status"] == "success"
    assert inf_res["localization_available"] is True
    assert Path(inf_res["mask_path"]).is_file()
    assert Path(inf_res["heatmap_path"]).is_file()
    assert Path(inf_res["overlay_path"]).is_file()

    # 4. Verify comparison evaluation generates training_comparison.json
    comp = compare_checkpoints(
        test_manifest=manifests["test"],
        pretrained_weights=PRETRAINED_PATH,
        finetuned_checkpoint=ckpt_dir / "best_model.pth",
        results_dir=results_dir,
        dataset_note="Synthetic smoke-test verification ONLY (not a real benchmark).",
    )
    assert (results_dir / "training_comparison.json").is_file()
    assert "pretrained_metrics" in comp and "finetuned_metrics" in comp
    assert "absolute_differences_finetuned_minus_pretrained" in comp

    # Original official pretrained checkpoint was NEVER modified
    assert PRETRAINED_PATH.stat().st_mtime == orig_mtime
