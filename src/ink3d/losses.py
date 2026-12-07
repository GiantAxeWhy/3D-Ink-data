"""Sheet-localized masked losses for 3D volumetric ink detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Ink3DMultiTaskLoss(nn.Module):
    """Combines:
    1. Masked label-smoothed BCE + Soft Dice on supervised 3D ink voxels.
    2. Explicit off-sheet anti-bleeding BCE penalty to keep ink locked to a single sheet.
    3. Auxiliary 3D recto surface BCE + Dice loss.
    """

    def __init__(
        self,
        *,
        ink_bce_weight: float = 1.0,
        ink_dice_weight: float = 1.0,
        pos_weight: float = 4.0,
        label_smoothing: float = 0.05,
        offsheet_bleed_weight: float = 0.5,
        surface_loss_weight: float = 0.35,
    ) -> None:
        super().__init__()
        self.ink_bce_weight = ink_bce_weight
        self.ink_dice_weight = ink_dice_weight
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing
        self.offsheet_bleed_weight = offsheet_bleed_weight
        self.surface_loss_weight = surface_loss_weight

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        ink_target: torch.Tensor,
        ink_mask: torch.Tensor,
        surface_target: torch.Tensor | None = None,
        offsheet_neg_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ink_logits = outputs["ink_logits"]
        eps = 1e-6

        # Smooth targets to resist pseudo-label noise (following vesuvius ink_3d_dino_guided)
        smoothed = ink_target * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        pw = torch.tensor(self.pos_weight, device=ink_logits.device, dtype=ink_logits.dtype)
        bce_map = F.binary_cross_entropy_with_logits(ink_logits, smoothed, pos_weight=pw, reduction="none")
        mask_sum = ink_mask.sum().clamp_min(1.0)
        ink_bce = (bce_map * ink_mask).sum() / mask_sum

        # Soft Dice strictly over on-sheet supervised voxels (where ink_mask >= 0.9)
        on_sheet = (ink_mask >= 0.9).to(ink_logits.dtype)
        probs = torch.sigmoid(ink_logits)
        inter = (probs * ink_target * on_sheet).sum()
        denom = ((probs + ink_target) * on_sheet).sum()
        ink_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

        total = self.ink_bce_weight * ink_bce + self.ink_dice_weight * ink_dice
        metrics: dict[str, float] = {
            "ink_bce": float(ink_bce.detach().item()),
            "ink_dice": float(ink_dice.detach().item()),
        }

        # Anti-bleeding penalty on adjacent off-sheet guard band
        if offsheet_neg_mask is not None and self.offsheet_bleed_weight > 0:
            guard_sum = offsheet_neg_mask.sum()
            if guard_sum > 0:
                zero_target = torch.zeros_like(ink_logits)
                bleed_bce = (
                    F.binary_cross_entropy_with_logits(ink_logits, zero_target, reduction="none")
                    * offsheet_neg_mask
                ).sum() / guard_sum.clamp_min(1.0)
                total = total + self.offsheet_bleed_weight * bleed_bce
                metrics["offsheet_bleed"] = float(bleed_bce.detach().item())

        # Auxiliary recto surface supervision
        if surface_target is not None and "surface_logits" in outputs and self.surface_loss_weight > 0:
            surf_logits = outputs["surface_logits"]
            surf_bce = F.binary_cross_entropy_with_logits(surf_logits, surface_target)
            surf_probs = torch.sigmoid(surf_logits)
            s_inter = (surf_probs * surface_target).sum()
            s_denom = (surf_probs + surface_target).sum()
            surf_dice = 1.0 - (2.0 * s_inter + 1.0) / (s_denom + 1.0)
            surf_loss = 0.5 * (surf_bce + surf_dice)
            total = total + self.surface_loss_weight * surf_loss
            metrics["surf_loss"] = float(surf_loss.detach().item())

        metrics["total"] = float(total.detach().item())
        return total, metrics
