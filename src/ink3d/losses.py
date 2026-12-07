"""Calibrated sheet-localized masked losses for 3D volumetric ink detection (Round 2).

Fixes Round 1 failure modes:
1. Balanced Focal-BCE (no extreme pos_weight=4 + label_smoothing equilibrium collapse at p=0.40).
2. Explicit exterior air negative supervision (`air_neg_mask`) so air gaps drop cleanly to p~0.
3. Masked surface supervision (`surface_mask`) so single-sheet cubes never falsely penalize
   other unlabeled papyrus wraps as background 0.
4. Off-sheet anti-bleeding guard penalty (`offsheet_neg_mask`) to keep ink locked to one sheet.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Ink3DMultiTaskLoss(nn.Module):
    def __init__(
        self,
        *,
        ink_bce_weight: float = 1.0,
        ink_dice_weight: float = 1.0,
        pos_weight: float = 1.5,
        focal_gamma: float = 1.5,
        label_smoothing: float = 0.0,
        offsheet_bleed_weight: float = 0.4,
        air_neg_weight: float = 0.25,
        surface_loss_weight: float = 0.35,
    ) -> None:
        super().__init__()
        self.ink_bce_weight = ink_bce_weight
        self.ink_dice_weight = ink_dice_weight
        self.pos_weight = pos_weight
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.offsheet_bleed_weight = offsheet_bleed_weight
        self.air_neg_weight = air_neg_weight
        self.surface_loss_weight = surface_loss_weight

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        ink_target: torch.Tensor,
        ink_mask: torch.Tensor,
        surface_target: torch.Tensor | None = None,
        offsheet_neg_mask: torch.Tensor | None = None,
        surface_mask: torch.Tensor | None = None,
        air_neg_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ink_logits = outputs["ink_logits"]
        probs = torch.sigmoid(ink_logits)

        # On-sheet supervised voxels (strictly ink_mask >= 0.9; off-sheet handled separately below)
        on_sheet = (ink_mask >= 0.9).to(ink_logits.dtype)
        on_sum = on_sheet.sum().clamp_min(1.0)

        target = ink_target
        if self.label_smoothing > 0.0:
            target = target * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        # Focal-weighted BCE strictly on supervised on-sheet voxels
        pw = torch.tensor(self.pos_weight, device=ink_logits.device, dtype=ink_logits.dtype)
        bce_raw = F.binary_cross_entropy_with_logits(ink_logits, target, pos_weight=pw, reduction="none")
        if self.focal_gamma > 0.0:
            # Continuous soft-target focal factor |p - y|^gamma
            focal_w = torch.abs(probs.detach() - target).pow(self.focal_gamma)
            bce_raw = bce_raw * (0.25 + 0.75 * focal_w)
        ink_bce = (bce_raw * on_sheet).sum() / on_sum

        # Soft Dice strictly over on-sheet supervised voxels
        inter = (probs * ink_target * on_sheet).sum()
        denom = ((probs + ink_target) * on_sheet).sum()
        ink_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

        total = self.ink_bce_weight * ink_bce + self.ink_dice_weight * ink_dice
        metrics: dict[str, float] = {
            "ink_bce": float(ink_bce.detach().item()),
            "ink_dice": float(ink_dice.detach().item()),
        }

        # Anti-bleeding penalty on adjacent off-sheet guard band (target == 0)
        if offsheet_neg_mask is not None and self.offsheet_bleed_weight > 0:
            guard_sum = offsheet_neg_mask.sum()
            if guard_sum > 0:
                zero_t = torch.zeros_like(ink_logits)
                bleed_bce = (
                    F.binary_cross_entropy_with_logits(ink_logits, zero_t, reduction="none")
                    * offsheet_neg_mask
                ).sum() / guard_sum.clamp_min(1.0)
                total = total + self.offsheet_bleed_weight * bleed_bce
                metrics["offsheet_bleed"] = float(bleed_bce.detach().item())

        # Exterior air negative supervision so empty air drops cleanly to p~0
        if air_neg_mask is not None and self.air_neg_weight > 0:
            air_sum = air_neg_mask.sum()
            if air_sum > 0:
                zero_t = torch.zeros_like(ink_logits)
                air_bce = (
                    F.binary_cross_entropy_with_logits(ink_logits, zero_t, reduction="none")
                    * air_neg_mask
                ).sum() / air_sum.clamp_min(1.0)
                total = total + self.air_neg_weight * air_bce
                metrics["air_neg"] = float(air_bce.detach().item())

        # Masked auxiliary recto surface supervision (never penalizes unlabeled wraps)
        if surface_target is not None and "surface_logits" in outputs and self.surface_loss_weight > 0:
            surf_logits = outputs["surface_logits"]
            surf_probs = torch.sigmoid(surf_logits)
            if surface_mask is not None:
                sm = surface_mask.to(surf_logits.dtype)
                sm_sum = sm.sum().clamp_min(1.0)
                surf_bce = (
                    F.binary_cross_entropy_with_logits(surf_logits, surface_target, reduction="none") * sm
                ).sum() / sm_sum
                s_inter = (surf_probs * surface_target * sm).sum()
                s_denom = ((surf_probs + surface_target) * sm).sum()
            else:
                surf_bce = F.binary_cross_entropy_with_logits(surf_logits, surface_target)
                s_inter = (surf_probs * surface_target).sum()
                s_denom = (surf_probs + surface_target).sum()
            surf_dice = 1.0 - (2.0 * s_inter + 1.0) / (s_denom + 1.0)
            surf_loss = 0.5 * (surf_bce + surf_dice)
            total = total + self.surface_loss_weight * surf_loss
            metrics["surf_loss"] = float(surf_loss.detach().item())

        metrics["total"] = float(total.detach().item())
        return total, metrics
