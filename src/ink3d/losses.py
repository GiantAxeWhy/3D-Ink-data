"""Calibrated sheet-localized masked losses for 3D volumetric ink detection (Round 3).

Fixes Round 1 & Round 2 failure modes:
1. Label-smoothing floor de-calibration (`calibrate_ink_targets`): source 2D ink-detection
   teachers (`new_canon_autoresearch_recipe`, `timesformer_scroll5`, `ink9um-hybrid3d2d`) were
   trained with BCE label smoothing, leaving non-ink papyrus at `0.13-0.25` instead of `0.00`.
   Rescaling `(<=0.28 -> 0.0, >=0.62 -> 1.0)` and down-weighting ambiguous transition borders
   restores sharp contrast (`no-ink -> 0.03`, `ink -> 0.80+`) while staying exact for binary 0/1 masks.
2. Balanced Focal-BCE + Masked Soft-Dice strictly over calibrated on-sheet supervised voxels.
3. Strong off-sheet anti-bleeding penalty (`offsheet_neg_mask`) so ink stays locked to one sheet.
4. Explicit exterior air negative supervision (`air_neg_mask`) so air gaps drop cleanly to p~0.
5. Masked auxiliary recto surface supervision (`surface_mask`) so single-sheet cubes never
   penalize other unlabeled papyrus wraps as background 0.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def calibrate_ink_targets(
    ink_target: torch.Tensor,
    *,
    low_floor: float = 0.28,
    high_ceil: float = 0.62,
    mid_weight: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """De-smooth teacher ink probabilities into clean `[0, 1]` targets + confidence weights.

    - `y <= low_floor`  -> clean negative `0.0` (weight `1.0`)
    - `y >= high_ceil`  -> clean positive `1.0` (weight `1.0`)
    - `low_floor < y < high_ceil` -> linear ramp in `(0, 1)` with down-weighted `mid_weight`
    Exact no-op on crisp binary `{0, 1}` targets (`0 -> 0.0 w=1`, `1 -> 1.0 w=1`).
    """
    span = max(high_ceil - low_floor, 1e-4)
    cal = ((ink_target - low_floor) / span).clamp(0.0, 1.0)
    is_confident = (ink_target <= low_floor) | (ink_target >= high_ceil)
    conf_w = torch.where(is_confident, torch.ones_like(cal), torch.full_like(cal, mid_weight))
    return cal, conf_w


class Ink3DMultiTaskLoss(nn.Module):
    def __init__(
        self,
        *,
        ink_bce_weight: float = 1.0,
        ink_dice_weight: float = 1.0,
        pos_weight: float = 2.0,
        focal_gamma: float = 1.0,
        tversky_alpha: float = 0.50,
        tversky_beta: float = 0.50,
        edge_grad_weight: float = 0.0,
        calibrate_targets: bool = True,
        low_floor: float = 0.28,
        high_ceil: float = 0.62,
        mid_weight: float = 0.15,
        offsheet_bleed_weight: float = 0.50,
        air_neg_weight: float = 0.30,
        surface_loss_weight: float = 0.40,
    ) -> None:
        super().__init__()
        self.ink_bce_weight = ink_bce_weight
        self.ink_dice_weight = ink_dice_weight
        self.pos_weight = pos_weight
        self.focal_gamma = focal_gamma
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.edge_grad_weight = edge_grad_weight
        self.calibrate_targets = calibrate_targets
        self.low_floor = low_floor
        self.high_ceil = high_ceil
        self.mid_weight = mid_weight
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
        if self.calibrate_targets:
            target, conf_w = calibrate_ink_targets(
                ink_target.to(ink_logits.dtype),
                low_floor=self.low_floor,
                high_ceil=self.high_ceil,
                mid_weight=self.mid_weight,
            )
            eff_mask = on_sheet * conf_w
        else:
            target = ink_target.to(ink_logits.dtype)
            eff_mask = on_sheet
        eff_sum = eff_mask.sum().clamp_min(1.0)

        # Focal-weighted BCE strictly on calibrated supervised on-sheet voxels
        pw = torch.tensor(self.pos_weight, device=ink_logits.device, dtype=ink_logits.dtype)
        bce_raw = F.binary_cross_entropy_with_logits(ink_logits, target, pos_weight=pw, reduction="none")
        if self.focal_gamma > 0.0:
            focal_w = torch.abs(probs.detach() - target).pow(self.focal_gamma)
            bce_raw = bce_raw * (0.25 + 0.75 * focal_w)
        ink_bce = (bce_raw * eff_mask).sum() / eff_sum

        # Soft Tversky / Dice over calibrated clean on-sheet targets
        # (alpha=beta=0.50 reduces identically to Soft-Dice; alpha>beta penalizes intra-letter FPs harder)
        tp = (probs * target * eff_mask).sum()
        fp = (probs * (1.0 - target) * eff_mask).sum()
        fn = ((1.0 - probs) * target * eff_mask).sum()
        ink_dice = 1.0 - (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)

        total = self.ink_bce_weight * ink_bce + self.ink_dice_weight * ink_dice
        metrics: dict[str, float] = {
            "ink_bce": float(ink_bce.detach().item()),
            "ink_dice": float(ink_dice.detach().item()),
        }

        # 3D masked spatial gradient loss (penalizes blobby stroke transitions & sharpens letter edges)
        if self.edge_grad_weight > 0.0:
            dz_m = eff_mask[:, :, 1:, :, :] * eff_mask[:, :, :-1, :, :]
            dy_m = eff_mask[:, :, :, 1:, :] * eff_mask[:, :, :, :-1, :]
            dx_m = eff_mask[:, :, :, :, 1:] * eff_mask[:, :, :, :, :-1]
            dz_err = torch.abs(
                (probs[:, :, 1:, :, :] - probs[:, :, :-1, :, :])
                - (target[:, :, 1:, :, :] - target[:, :, :-1, :, :])
            )
            dy_err = torch.abs(
                (probs[:, :, :, 1:, :] - probs[:, :, :, :-1, :])
                - (target[:, :, :, 1:, :] - target[:, :, :, :-1, :])
            )
            dx_err = torch.abs(
                (probs[:, :, :, :, 1:] - probs[:, :, :, :, :-1])
                - (target[:, :, :, :, 1:] - target[:, :, :, :, :-1])
            )
            edge_num = (dz_err * dz_m).sum() + (dy_err * dy_m).sum() + (dx_err * dx_m).sum()
            edge_den = (dz_m.sum() + dy_m.sum() + dx_m.sum()).clamp_min(1.0)
            edge_loss = edge_num / edge_den
            total = total + self.edge_grad_weight * edge_loss
            metrics["edge_grad"] = float(edge_loss.detach().item())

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
