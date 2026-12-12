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

    @staticmethod
    def _masked_batch_mean(
        loss_per_voxel: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize masked loss per sample `[B]` before averaging across valid batch items.

        Prevents dense multi-sheet cubes (e.g. PHercParis4, ~1.6M supervised voxels) from
        outweighing sparse single-sheet native cubes (~170k voxels) by 10x when batch_size >= 2.
        """
        dims = tuple(range(1, loss_per_voxel.ndim))
        m_sum = mask.sum(dim=dims)
        valid = m_sum > 0
        if not torch.any(valid):
            return loss_per_voxel.sum() * 0.0
        per_sample = (loss_per_voxel * mask).sum(dim=dims) / m_sum.clamp_min(1.0)
        return per_sample[valid].mean()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        ink_target: torch.Tensor,
        ink_mask: torch.Tensor,
        surface_target: torch.Tensor | None = None,
        offsheet_neg_mask: torch.Tensor | None = None,
        surface_mask: torch.Tensor | None = None,
        air_neg_mask: torch.Tensor | None = None,
        is_curated: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ink_logits = outputs["ink_logits"]
        probs = torch.sigmoid(ink_logits)
        dims = tuple(range(1, ink_logits.ndim))

        # On-sheet supervised voxels (strictly ink_mask >= 0.9; off-sheet handled separately below)
        on_sheet = (ink_mask >= 0.9).to(ink_logits.dtype)
        raw_t = ink_target.to(ink_logits.dtype)
        if self.calibrate_targets:
            cal_t, conf_w = calibrate_ink_targets(
                raw_t,
                low_floor=self.low_floor,
                high_ceil=self.high_ceil,
                mid_weight=self.mid_weight,
            )
            if is_curated is not None:
                cur_view = is_curated.to(device=ink_logits.device, dtype=torch.bool).view(-1, *([1] * (ink_logits.ndim - 1)))
                target = torch.where(cur_view, raw_t, cal_t)
                eff_mask = torch.where(cur_view, on_sheet, on_sheet * conf_w)
            else:
                target = cal_t
                eff_mask = on_sheet * conf_w
        else:
            target = raw_t
            eff_mask = on_sheet

        # Per-example normalized Focal-weighted BCE strictly on calibrated supervised on-sheet voxels
        pw = torch.tensor(self.pos_weight, device=ink_logits.device, dtype=ink_logits.dtype)
        bce_raw = F.binary_cross_entropy_with_logits(ink_logits, target, pos_weight=pw, reduction="none")
        if self.focal_gamma > 0.0:
            focal_w = torch.abs(probs.detach() - target).pow(self.focal_gamma)
            bce_raw = bce_raw * (0.25 + 0.75 * focal_w)
        ink_bce = self._masked_batch_mean(bce_raw, eff_mask)

        # Per-example normalized Soft Tversky / Dice over positive-containing samples
        # (Clean-blank hard-negative cubes with 0 positive ink are supervised via Focal-BCE so
        # Tversky does not saturate to ~1.0 with unstable gradients on empty targets.)
        tp_b = (probs * target * eff_mask).sum(dim=dims)
        fp_b = (probs * (1.0 - target) * eff_mask).sum(dim=dims)
        fn_b = ((1.0 - probs) * target * eff_mask).sum(dim=dims)
        pos_b = (target * eff_mask).sum(dim=dims)
        has_pos = pos_b >= 1.0
        if torch.any(has_pos):
            tversky_b = 1.0 - (tp_b + 1.0) / (tp_b + self.tversky_alpha * fp_b + self.tversky_beta * fn_b + 1.0)
            ink_dice = tversky_b[has_pos].mean()
        else:
            ink_dice = ink_logits.sum() * 0.0

        total = self.ink_bce_weight * ink_bce + self.ink_dice_weight * ink_dice
        metrics: dict[str, float] = {
            "ink_bce": float(ink_bce.detach().item()),
            "ink_dice": float(ink_dice.detach().item()),
        }

        # Optional 3D masked spatial gradient loss (per-example normalized; off by default in Round 7)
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
            edge_num_b = (dz_err * dz_m).sum(dim=dims) + (dy_err * dy_m).sum(dim=dims) + (dx_err * dx_m).sum(dim=dims)
            edge_den_b = dz_m.sum(dim=dims) + dy_m.sum(dim=dims) + dx_m.sum(dim=dims)
            valid_e = edge_den_b > 0
            edge_loss = (edge_num_b[valid_e] / edge_den_b[valid_e].clamp_min(1.0)).mean() if torch.any(valid_e) else (ink_logits.sum() * 0.0)
            total = total + self.edge_grad_weight * edge_loss
            metrics["edge_grad"] = float(edge_loss.detach().item())

        # Per-example normalized anti-bleeding penalty on adjacent off-sheet guard band (target == 0)
        if offsheet_neg_mask is not None and self.offsheet_bleed_weight > 0:
            guard_m = offsheet_neg_mask.to(ink_logits.dtype)
            if guard_m.sum() > 0:
                zero_t = torch.zeros_like(ink_logits)
                bleed_raw = F.binary_cross_entropy_with_logits(ink_logits, zero_t, reduction="none")
                bleed_bce = self._masked_batch_mean(bleed_raw, guard_m)
                total = total + self.offsheet_bleed_weight * bleed_bce
                metrics["offsheet_bleed"] = float(bleed_bce.detach().item())

        # Per-example normalized exterior air negative supervision so empty air drops cleanly to p~0
        if air_neg_mask is not None and self.air_neg_weight > 0:
            air_m = air_neg_mask.to(ink_logits.dtype)
            if air_m.sum() > 0:
                zero_t = torch.zeros_like(ink_logits)
                air_raw = F.binary_cross_entropy_with_logits(ink_logits, zero_t, reduction="none")
                air_bce = self._masked_batch_mean(air_raw, air_m)
                total = total + self.air_neg_weight * air_bce
                metrics["air_neg"] = float(air_bce.detach().item())

        # Per-example normalized masked auxiliary recto surface supervision (never penalizes unlabeled wraps)
        if surface_target is not None and "surface_logits" in outputs and self.surface_loss_weight > 0:
            surf_logits = outputs["surface_logits"]
            surf_probs = torch.sigmoid(surf_logits)
            surf_t = surface_target.to(surf_logits.dtype)
            if surface_mask is not None:
                sm = surface_mask.to(surf_logits.dtype)
            else:
                sm = torch.ones_like(surf_logits)
            sm_sum_b = sm.sum(dim=dims)
            valid_s = sm_sum_b > 0
            if torch.any(valid_s):
                surf_bce_raw = F.binary_cross_entropy_with_logits(surf_logits, surf_t, reduction="none")
                surf_bce = self._masked_batch_mean(surf_bce_raw, sm)
                s_inter_b = (surf_probs * surf_t * sm).sum(dim=dims)
                s_denom_b = ((surf_probs + surf_t) * sm).sum(dim=dims)
                surf_dice_b = 1.0 - (2.0 * s_inter_b + 1.0) / (s_denom_b + 1.0)
                surf_dice = surf_dice_b[valid_s].mean()
                surf_loss = 0.5 * (surf_bce + surf_dice)
                total = total + self.surface_loss_weight * surf_loss
                metrics["surf_loss"] = float(surf_loss.detach().item())

        metrics["total"] = float(total.detach().item())
        return total, metrics
