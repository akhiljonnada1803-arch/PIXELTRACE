"""Official TruFor training losses adapted cleanly from `TruFor_train_test/lib/core/`.

Implements:
1. `TruForDiceEntropyLoss` — 0.3 * Weighted CrossEntropy + 0.7 * Binary Dice Loss
   (from `TruFor_train_test/lib/core/criterion.py`)
2. `TruForConfidenceMSELoss` — MSE between sigmoid(conf) and True Class Probability (TCP)
   on valid interior/exterior pixels using morphological erosion/dilation
   (from `TruFor_train_test/lib/core/criterion_conf.py`)
3. `TruForDetectionBCELoss` — Class-weighted BCEWithLogitsLoss for image-level score
   (from `TruFor_train_test/lib/core/criterion_det.py`)
4. `TruForCombinedLoss` — Configurable weighted sum returning total loss + breakdown dict.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TruForDiceEntropyLoss(nn.Module):
    """Official TruFor localization loss: 0.3 * CE + 0.7 * Binary Dice."""

    def __init__(
        self,
        class_weights: Optional[Sequence[float]] = (0.5, 2.5),
        ignore_label: int = -1,
        smooth: float = 1.0,
        exponent: float = 2.0,
    ) -> None:
        super().__init__()
        self.ignore_label = ignore_label
        self.smooth = smooth
        self.exponent = exponent
        weight_tensor = (
            torch.tensor(list(class_weights), dtype=torch.float32) if class_weights is not None else None
        )
        self.register_buffer("class_weights", weight_tensor)

    def _binary_dice_loss(
        self, pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        pred_f = pred.reshape(pred.shape[0], -1)
        target_f = target.reshape(target.shape[0], -1)
        mask_f = valid_mask.reshape(valid_mask.shape[0], -1)

        num = torch.sum((pred_f * target_f) * mask_f, dim=1) * 2.0 + self.smooth
        den = (
            torch.sum((pred_f.pow(self.exponent) + target_f.pow(self.exponent)) * mask_f, dim=1)
            + max(self.smooth, 1e-5)
        )
        return 1.0 - torch.mean(num / den)

    def forward(self, score: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if score.shape[2:] != target.shape[1:]:
            score = F.interpolate(score, size=target.shape[1:], mode="bilinear", align_corners=False)

        weights = self.class_weights.to(score.device) if self.class_weights is not None else None
        ce_loss = F.cross_entropy(score, target.long(), weight=weights, ignore_index=self.ignore_label)

        probs = F.softmax(score, dim=1)
        valid_mask = (target != self.ignore_label).float()
        fg_target = (target == 1).float()
        dice_loss = self._binary_dice_loss(probs[:, 1], fg_target, valid_mask)
        return 0.3 * ce_loss + 0.7 * dice_loss


class TruForConfidenceMSELoss(nn.Module):
    """Official TruFor reliability/confidence MSE loss against True Class Probability."""

    def __init__(
        self,
        ignore_label: int = -1,
        erode_kernel: int = 15,
        dilate_kernel: int = 11,
    ) -> None:
        super().__init__()
        self.ignore_label = ignore_label
        self.erode_kernel = erode_kernel
        self.dilate_kernel = dilate_kernel

    def _boundary_safe_targets(self, gt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gt_4d = gt[:, None, :, :]
        gt1 = 1.0 - F.max_pool2d(
            1.0 - gt_4d,
            kernel_size=self.erode_kernel,
            stride=1,
            padding=(self.erode_kernel - 1) // 2,
        )[:, 0]
        gt0 = 1.0 - F.max_pool2d(
            gt_4d,
            kernel_size=self.dilate_kernel,
            stride=1,
            padding=(self.dilate_kernel - 1) // 2,
        )[:, 0]
        return gt0, gt1

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, conf: torch.Tensor
    ) -> torch.Tensor:
        h, w = target.shape[1], target.shape[2]
        if pred.shape[2:] != (h, w):
            pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
        if conf.shape[2:] != (h, w):
            conf = F.interpolate(conf, size=(h, w), mode="bilinear", align_corners=False)

        conf_sig = torch.sigmoid(conf).squeeze(1)
        probs = F.softmax(pred.detach(), dim=1)  # detach loc probs as TCP teacher target

        target0, target1 = self._boundary_safe_targets((target == 1).float())
        tcp = probs[:, 1] * target1 + probs[:, 0] * target0

        valid = torch.logical_and(
            target != self.ignore_label,
            torch.logical_or(target1 > 0, target0 > 0),
        )
        if not torch.any(valid):
            return conf_sig.sum() * 0.0

        return F.mse_loss(conf_sig[valid], tcp[valid])


class TruForDetectionBCELoss(nn.Module):
    """Official TruFor image-level detection loss (class-weighted BCE with logits)."""

    def __init__(self, pos_weight: float = 0.5 / 0.7, neg_weight: float = 0.5 / 0.3) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight

    def forward(self, det_logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        target_det = (
            torch.count_nonzero(target_mask * (target_mask >= 0), dim=(-1, -2)) > 3
        ).float().clamp(0.0, 1.0)
        sample_weights = target_det * self.pos_weight + (1.0 - target_det) * self.neg_weight
        logits = det_logits.reshape(-1)
        return F.binary_cross_entropy_with_logits(
            logits, target_det, weight=sample_weights, reduction="mean"
        )


class TruForCombinedLoss(nn.Module):
    """Weighted combination of official TruFor localization, confidence, and detection losses."""

    def __init__(
        self,
        loc_weight: float = 1.0,
        conf_weight: float = 1.0,
        det_weight: float = 0.5,
        class_weights: Optional[Sequence[float]] = (0.5, 2.5),
        ignore_label: int = -1,
    ) -> None:
        super().__init__()
        self.loc_weight = float(loc_weight)
        self.conf_weight = float(conf_weight)
        self.det_weight = float(det_weight)

        self.loc_loss = TruForDiceEntropyLoss(
            class_weights=class_weights, ignore_label=ignore_label
        )
        self.conf_loss = TruForConfidenceMSELoss(ignore_label=ignore_label)
        self.det_loss = TruForDetectionBCELoss()

    def forward(
        self,
        pred: torch.Tensor,
        conf: Optional[torch.Tensor],
        det: Optional[torch.Tensor],
        target_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = pred.sum() * 0.0
        breakdown: Dict[str, float] = {"loc": 0.0, "conf": 0.0, "det": 0.0}

        if self.loc_weight > 0.0:
            l_loc = self.loc_loss(pred, target_mask)
            total = total + self.loc_weight * l_loc
            breakdown["loc"] = float(l_loc.detach().item())

        if self.conf_weight > 0.0 and conf is not None:
            l_conf = self.conf_loss(pred, target_mask, conf)
            total = total + self.conf_weight * l_conf
            breakdown["conf"] = float(l_conf.detach().item())

        if self.det_weight > 0.0 and det is not None:
            l_det = self.det_loss(det, target_mask)
            total = total + self.det_weight * l_det
            breakdown["det"] = float(l_det.detach().item())

        breakdown["total"] = float(total.detach().item())
        return total, breakdown
