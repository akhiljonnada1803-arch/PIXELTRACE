"""Reproducible TruFor fine-tuning pipeline for PIXELTRACE Member 2.

Designed for 4 GB VRAM GPUs (e.g., NVIDIA GeForce RTX 3050 Laptop GPU) using:
- Official GRIP-UNINA TruFor architecture (`detconfcmx`: RGB + Noiseprint++ CMX)
- Official TruFor objectives (`DiceEntropyLoss`, `ConfMSE`, `DetBCE`)
- Selective module freezing (`dncnn` + `backbone` frozen by default) & optional unfreezing
- Patch-based training, gradient accumulation, AMP FP16 mixed precision, gradient clipping
- Validation per epoch, early stopping, best/last checkpointing, exact resume support
- Real training logs and matplotlib plots (`training_loss.png`, `validation_loss.png`,
  `detection_metrics.png`, `localization_metrics.png`)

Never modifies `member2/model/weights/trufor.pth.tar`.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER2_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2.src.evaluation import (
    compute_detection_metrics,
    compute_localization_metrics_single,
)
from member2.src.inference import _build_trufor_config
from member2.training.dataset import TruForManipulationDataset
from member2.training.losses import TruForCombinedLoss

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def build_trufor_model(
    weights_path: Path,
    trufor_src_dir: Path,
    device: torch.device,
) -> nn.Module:
    """Instantiate the official TruFor architecture and load pretrained weights."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"TruFor checkpoint not found: {weights_path}")

    src_str = str(trufor_src_dir.resolve())
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    from models.cmx.builder_np_conf import myEncoderDecoder as ConfCMX

    cfg = _build_trufor_config(trufor_src_dir, weights_path)
    model = ConfCMX(cfg=cfg)

    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    return model.to(device)


def apply_freeze_policy(
    model: nn.Module,
    freeze_modules: Sequence[str],
    freeze_bn_on_small_batch: bool = False,
) -> Dict[str, int]:
    """Freeze selected top-level TruFor submodules and return parameter counts."""
    freeze_set = set(freeze_modules)
    for param in model.parameters():
        param.requires_grad = True

    for name in freeze_set:
        module = getattr(model, name, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad = False
        else:
            logger.warning("Requested freeze module '%s' not found on TruFor model.", name)

    # Keep frozen modules in eval mode; optionally lock BN layers for batch_size=1 stability
    model.train()
    for name in freeze_set:
        module = getattr(model, name, None)
        if module is not None:
            module.eval()

    if freeze_bn_on_small_batch:
        for mod in model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                mod.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(total_params - trainable_params),
    }


def _set_train_modes(
    model: nn.Module,
    freeze_modules: Sequence[str],
    freeze_bn_on_small_batch: bool,
) -> None:
    model.train()
    for name in freeze_modules:
        mod = getattr(model, name, None)
        if mod is not None:
            mod.eval()
    if freeze_bn_on_small_batch:
        for mod in model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                mod.eval()


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
    momentum: float = 0.9,
) -> torch.optim.Optimizer:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found. Adjust model.freeze_modules.")
    opt_lower = optimizer_name.lower()
    if opt_lower == "adamw":
        return torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    if opt_lower == "sgd":
        return torch.optim.SGD(trainable, lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Use 'adamw' or 'sgd'.")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    epochs: int,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    sched = scheduler_name.lower()
    if sched == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if sched == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.5)
    if sched in {"none", ""}:
        return None
    raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Use 'cosine', 'step', or 'none'.")


def save_training_plots(history: Sequence[Dict[str, Any]], log_dir: Path) -> Dict[str, str]:
    """Generate real training curves from measured epoch history."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log_dir.mkdir(parents=True, exist_ok=True)
    epochs = [int(h["epoch"]) for h in history]
    saved: Dict[str, str] = {}

    def _single_plot(filename: str, series: Sequence[Tuple[str, List[float]]], ylabel: str, title: str) -> None:
        out_path = log_dir / filename
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=130)
        for label, vals in series:
            ax.plot(epochs, vals, marker="o", linewidth=1.8, label=label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved[filename] = str(out_path)

    _single_plot(
        "training_loss.png",
        [
            ("Total", [float(h["train_loss"]) for h in history]),
            ("Loc", [float(h["train_loc_loss"]) for h in history]),
            ("Conf", [float(h["train_conf_loss"]) for h in history]),
            ("Det", [float(h["train_det_loss"]) for h in history]),
        ],
        ylabel="Loss",
        title="TruFor Training Loss",
    )
    _single_plot(
        "validation_loss.png",
        [("Validation Loss", [float(h["val_loss"]) for h in history])],
        ylabel="Loss",
        title="TruFor Validation Loss",
    )
    _single_plot(
        "detection_metrics.png",
        [
            ("Precision", [float(h["val_precision"]) for h in history]),
            ("Recall", [float(h["val_recall"]) for h in history]),
            ("F1", [float(h["val_f1"]) for h in history]),
        ],
        ylabel="Score",
        title="Validation Detection Metrics",
    )
    _single_plot(
        "localization_metrics.png",
        [
            ("IoU", [float(h["val_iou"]) for h in history]),
            ("Dice", [float(h["val_dice"]) for h in history]),
        ],
        ylabel="Score",
        title="Validation Localization Metrics",
    )
    return saved


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: TruForCombinedLoss,
    device: torch.device,
    use_amp: bool,
    max_samples: Optional[int] = None,
) -> Dict[str, float]:
    """Run validation epoch and compute loss, detection, and localization metrics."""
    model.eval()
    losses: List[float] = []
    y_true: List[int] = []
    y_pred: List[int] = []
    y_scores: List[float] = []
    ious: List[float] = []
    dices: List[float] = []

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if max_samples is not None and idx >= max_samples:
                break
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            labels = batch["label"]

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred, conf, det, _npp = model(images)
                loss, _ = criterion(pred, conf, det, masks)

            losses.append(float(loss.detach().item()))

            probs = F.softmax(pred, dim=1)[:, 1].detach().cpu().numpy()
            if det is not None:
                det_probs = torch.sigmoid(det).reshape(-1).detach().cpu().numpy()
            else:
                det_probs = np.percentile(probs, 99.5, axis=(1, 2))

            masks_np = masks.detach().cpu().numpy()
            labels_np = labels.detach().cpu().numpy()

            for b in range(images.shape[0]):
                sc = float(np.clip(det_probs[b], 0.0, 1.0))
                yt = int(labels_np[b])
                yp = 1 if sc >= 0.5 else 0
                y_true.append(yt)
                y_pred.append(yp)
                y_scores.append(sc)

                if yt == 1:
                    valid = masks_np[b] >= 0
                    gt_b = (masks_np[b] == 1).astype(np.uint8)
                    pr_b = (probs[b] >= 0.5).astype(np.uint8)
                    gt_b = np.where(valid, gt_b, 0)
                    pr_b = np.where(valid, pr_b, 0)
                    lm = compute_localization_metrics_single(gt_b, pr_b)
                    ious.append(lm["iou"])
                    dices.append(lm["dice"])

    det_m = compute_detection_metrics(y_true, y_pred, y_scores)
    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_accuracy": float(det_m["accuracy"]),
        "val_precision": float(det_m["precision"]),
        "val_recall": float(det_m["recall"]),
        "val_f1": float(det_m["f1_score"]),
        "val_iou": float(np.mean(ious)) if ious else 0.0,
        "val_dice": float(np.mean(dices)) if dices else 0.0,
    }


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    best_metric: float,
    config: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "best_metric": best_metric,
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        },
    }
    if torch.cuda.is_available():
        payload["rng_state"]["cuda"] = torch.cuda.get_rng_state_all()
    torch.save(payload, str(path))


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def train(config: Dict[str, Any], resume: bool = False) -> Dict[str, Any]:
    """Execute full reproducible TruFor fine-tuning loop from config dictionary."""
    seed = int(config.get("seed", 42))
    set_seed(seed)

    device = resolve_device(str(config.get("device", "auto")))
    paths_cfg = config["paths"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    loss_cfg = config["loss"]
    tr_cfg = config["training"]

    pretrained_path = _resolve_path(paths_cfg["pretrained_weights"])
    trufor_src_dir = _resolve_path(paths_cfg["trufor_src_dir"])
    train_manifest = _resolve_path(paths_cfg["train_manifest"])
    val_manifest = _resolve_path(paths_cfg["val_manifest"])
    ckpt_dir = _resolve_path(paths_cfg["checkpoint_dir"])
    log_dir = _resolve_path(paths_cfg["log_dir"])

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Safety check: never allow checkpoint_dir to overwrite the original pretrained weights
    if (ckpt_dir / pretrained_path.name).resolve() == pretrained_path.resolve():
        raise ValueError("checkpoint_dir must not overwrite the original pretrained weights.")

    if not train_manifest.is_file():
        raise FileNotFoundError(
            f"Train manifest not found: {train_manifest}. "
            "Run `python -m member2.training.prepare_dataset` first."
        )
    if not val_manifest.is_file():
        raise FileNotFoundError(
            f"Validation manifest not found: {val_manifest}. "
            "Run `python -m member2.training.prepare_dataset` first."
        )

    patch_size = int(data_cfg.get("patch_size", 256))
    batch_size = int(data_cfg.get("batch_size", 1))
    num_workers = int(data_cfg.get("num_workers", 0))
    ignore_label = int(data_cfg.get("ignore_label", -1))

    train_ds = TruForManipulationDataset.from_manifest(
        train_manifest,
        patch_size=patch_size,
        augment=True,
        aug_cfg=data_cfg.get("augment", {}),
        ignore_label=ignore_label,
        seed=seed,
    )
    val_ds = TruForManipulationDataset.from_manifest(
        val_manifest,
        patch_size=patch_size,
        augment=False,
        ignore_label=ignore_label,
        val_max_side=data_cfg.get("val_max_side", 1024),
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=bool(data_cfg.get("pin_memory", True) and device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=bool(data_cfg.get("pin_memory", True) and device.type == "cuda"),
    )

    logger.info(
        "Starting TruFor fine-tuning on %s | train=%d, val=%d, patch=%d, batch=%d, grad_accum=%d",
        device,
        len(train_ds),
        len(val_ds),
        patch_size,
        batch_size,
        int(tr_cfg.get("grad_accumulation_steps", 1)),
    )

    model = build_trufor_model(pretrained_path, trufor_src_dir, device)
    freeze_modules = list(model_cfg.get("freeze_modules", ["dncnn", "backbone"]))
    freeze_bn = bool(model_cfg.get("freeze_batchnorm_on_small_batch", True)) and batch_size == 1
    param_stats = apply_freeze_policy(model, freeze_modules, freeze_bn_on_small_batch=freeze_bn)
    logger.info("Parameters: %s", param_stats)

    criterion = TruForCombinedLoss(
        loc_weight=float(loss_cfg.get("loc_weight", 1.0)),
        conf_weight=float(loss_cfg.get("conf_weight", 1.0)),
        det_weight=float(loss_cfg.get("det_weight", 0.5)),
        class_weights=loss_cfg.get("class_weights", [0.5, 2.5]),
        ignore_label=ignore_label,
    ).to(device)

    epochs = int(tr_cfg.get("epochs", 10))
    lr = float(tr_cfg.get("learning_rate", 1e-4))
    wd = float(tr_cfg.get("weight_decay", 1e-4))
    momentum = float(tr_cfg.get("momentum", 0.9))
    grad_accum = max(1, int(tr_cfg.get("grad_accumulation_steps", 4)))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
    use_amp = bool(tr_cfg.get("mixed_precision", True) and device.type == "cuda")
    patience = int(tr_cfg.get("early_stopping_patience", 4))
    monitor_metric = str(tr_cfg.get("monitor_metric", "val_loss"))
    lower_is_better = monitor_metric == "val_loss"
    best_metric = float("inf") if lower_is_better else float("-inf")
    max_val_samples = tr_cfg.get("max_val_samples")
    unfreeze_epoch = model_cfg.get("unfreeze_backbone_at_epoch")

    optimizer = build_optimizer(model, str(tr_cfg.get("optimizer", "adamw")), lr, wd, momentum)
    scheduler = build_scheduler(optimizer, str(tr_cfg.get("scheduler", "cosine")), epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    start_epoch = 1
    history: List[Dict[str, Any]] = []
    epochs_no_improve = 0

    last_ckpt_path = ckpt_dir / "last_checkpoint.pth"
    best_ckpt_path = ckpt_dir / "best_model.pth"
    history_path = ckpt_dir / "training_history.json"
    saved_cfg_path = ckpt_dir / "training_config.yaml"

    if resume and last_ckpt_path.is_file():
        logger.info("Resuming training from %s", last_ckpt_path)
        ckpt = torch.load(str(last_ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt["best_metric"])
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        logger.info("Resumed at epoch %d (best %s=%.6f)", start_epoch, monitor_metric, best_metric)

    # Save exact effective config used for this run
    saved_cfg_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, epochs + 1):
        if unfreeze_epoch is not None and epoch == int(unfreeze_epoch) and "backbone" in freeze_modules:
            freeze_modules = [m for m in freeze_modules if m != "backbone"]
            param_stats = apply_freeze_policy(model, freeze_modules, freeze_bn_on_small_batch=freeze_bn)
            new_lr = lr * float(model_cfg.get("unfreeze_lr_factor", 0.1))
            optimizer = build_optimizer(model, str(tr_cfg.get("optimizer", "adamw")), new_lr, wd, momentum)
            scheduler = build_scheduler(
                optimizer, str(tr_cfg.get("scheduler", "cosine")), max(1, epochs - epoch + 1)
            )
            logger.info("Unfroze backbone at epoch %d (new_lr=%.2e, stats=%s)", epoch, new_lr, param_stats)

        t0 = time.perf_counter()
        _set_train_modes(model, freeze_modules, freeze_bn)
        optimizer.zero_grad(set_to_none=True)

        train_totals: List[float] = []
        train_locs: List[float] = []
        train_confs: List[float] = []
        train_dets: List[float] = []

        try:
            for step, batch in enumerate(train_loader, start=1):
                images = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    pred, conf, det, _npp = model(images)
                    loss, breakdown = criterion(pred, conf, det, masks)
                    scaled_loss = loss / float(grad_accum)

                if scaler is not None and use_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                train_totals.append(breakdown["total"])
                train_locs.append(breakdown["loc"])
                train_confs.append(breakdown["conf"])
                train_dets.append(breakdown["det"])

                should_step = (step % grad_accum == 0) or (step == len(train_loader))
                if should_step:
                    if scaler is not None and use_amp:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], max_grad_norm
                        )
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], max_grad_norm
                        )
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        except RuntimeError as exc:
            if device.type == "cuda" and "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                raise RuntimeError(
                    "CUDA out of memory during training. Reduce `data.patch_size`, keep "
                    "`batch_size: 1`, or keep `backbone` in `model.freeze_modules`."
                ) from exc
            raise

        val_metrics = evaluate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            max_samples=int(max_val_samples) if max_val_samples is not None else None,
        )

        if scheduler is not None:
            scheduler.step()

        duration_s = round(time.perf_counter() - t0, 3)
        current_lr = float(optimizer.param_groups[0]["lr"])
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
            if device.type == "cuda"
            else 0.0
        )

        row: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(train_totals)), 6),
            "train_loc_loss": round(float(np.mean(train_locs)), 6),
            "train_conf_loss": round(float(np.mean(train_confs)), 6),
            "train_det_loss": round(float(np.mean(train_dets)), 6),
            "val_loss": round(val_metrics["val_loss"], 6),
            "val_accuracy": round(val_metrics["val_accuracy"], 6),
            "val_precision": round(val_metrics["val_precision"], 6),
            "val_recall": round(val_metrics["val_recall"], 6),
            "val_f1": round(val_metrics["val_f1"], 6),
            "val_iou": round(val_metrics["val_iou"], 6),
            "val_dice": round(val_metrics["val_dice"], 6),
            "learning_rate": current_lr,
            "gpu_peak_memory_mb": peak_vram_mb,
            "epoch_duration_s": duration_s,
        }
        history.append(row)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | F1=%.4f | IoU=%.4f | Dice=%.4f | "
            "lr=%.2e | VRAM=%.1f MB | %.2fs",
            epoch,
            epochs,
            row["train_loss"],
            row["val_loss"],
            row["val_f1"],
            row["val_iou"],
            row["val_dice"],
            current_lr,
            peak_vram_mb,
            duration_s,
        )

        current_val = float(row[monitor_metric])
        improved = (current_val < best_metric) if lower_is_better else (current_val > best_metric)
        if improved:
            best_metric = current_val
            epochs_no_improve = 0
            _save_checkpoint(best_ckpt_path, model, optimizer, scheduler, scaler, epoch, best_metric, config)
            logger.info("Saved new best checkpoint (%s=%.6f) -> %s", monitor_metric, best_metric, best_ckpt_path)
        else:
            epochs_no_improve += 1

        if bool(tr_cfg.get("save_every_epoch", True)):
            _save_checkpoint(last_ckpt_path, model, optimizer, scheduler, scaler, epoch, best_metric, config)

        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if epochs_no_improve >= patience:
            logger.info("Early stopping triggered after %d epochs without improvement.", patience)
            break

    plots = save_training_plots(history, log_dir) if history else {}
    return {
        "device": str(device),
        "param_stats": param_stats,
        "epochs_completed": len(history),
        "best_metric_name": monitor_metric,
        "best_metric_value": best_metric,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history_path": str(history_path),
        "plots": plots,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TruFor for PIXELTRACE Member 2.")
    parser.add_argument(
        "--config",
        type=Path,
        default=MEMBER2_ROOT / "training" / "config.yaml",
        help="Path to YAML training config.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from `checkpoint_dir/last_checkpoint.pth`.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    summary = train(cfg, resume=args.resume)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "history"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
