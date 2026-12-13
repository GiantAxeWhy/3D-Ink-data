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
        uv_proj_bce_weight: float = 0.0,
        uv_local_rank_weight: float = 0.0,
        uv_depth_margin_weight: float = 0.0,
        uv_rank_margin: float = 0.50,
        uv_depth_margin: float = 0.75,
        uv_smooth_max_tau: float = 0.25,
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
        self.uv_proj_bce_weight = uv_proj_bce_weight
        self.uv_local_rank_weight = uv_local_rank_weight
        self.uv_depth_margin_weight = uv_depth_margin_weight
        self.uv_rank_margin = uv_rank_margin
        self.uv_depth_margin = uv_depth_margin
        self.uv_smooth_max_tau = uv_smooth_max_tau

    @staticmethod
    def _masked_batch_mean(
        loss_per_voxel: torch.Tensor,
        mask: torch.Tensor,
        source_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FP32 per-sample `[B]` masked mean with optional post-normalization source weighting."""
        lv = loss_per_voxel.float()
        m = mask.float()
        dims = tuple(range(1, lv.ndim))
        m_sum = m.sum(dim=dims)
        valid = m_sum > 0
        if not torch.any(valid):
            return lv.sum() * 0.0
        per_sample = (lv * m).sum(dim=dims) / m_sum.clamp_min(1.0)
        if source_weight is not None:
            sw = source_weight.to(device=lv.device, dtype=torch.float32).view(-1)
            sw_v = sw[valid]
            return (per_sample[valid] * sw_v).sum() / sw_v.sum().clamp_min(1e-6)
        return per_sample[valid].mean()

    @staticmethod
    def _sample_3d_logits_at_zyx(
        logits_5d: torch.Tensor,
        zyx_b_n_3: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable trilinear `grid_sample` (`align_corners=False`) at crop-local `(z, y, x)`."""
        B, _, D, H, W = logits_5d.shape
        # PyTorch grid_sample expects last dim in (x, y, z) normalized via 2*(coord + 0.5)/size - 1
        gx = 2.0 * (zyx_b_n_3[..., 2] + 0.5) / float(W) - 1.0
        gy = 2.0 * (zyx_b_n_3[..., 1] + 0.5) / float(H) - 1.0
        gz = 2.0 * (zyx_b_n_3[..., 0] + 0.5) / float(D) - 1.0
        grid = torch.stack([gx, gy, gz], dim=-1).view(B, -1, 1, 1, 3)
        sampled = F.grid_sample(
            logits_5d.float(),
            grid.float(),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return sampled.view(B, -1)

    def _compute_direct_recto_losses(
        self,
        ink_logits: torch.Tensor,
        uv_zyx: torch.Tensor,
        uv_normals_zyx: torch.Tensor,
        uv_ink_target: torch.Tensor,
        uv_tile_id: torch.Tensor,
        uv_valid: torch.Tensor,
        offsheet_safe_mask: torch.Tensor | None = None,
        is_curated: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Direct differentiable recto projection BCE + within-tile ranking + normal depth margin."""
        out: dict[str, torch.Tensor] = {}
        B = ink_logits.shape[0]
        device = ink_logits.device
        zero = ink_logits.float().sum() * 0.0

        recto_offs = (-1.5, -0.75, 0.0, 0.75, 1.5)
        samples_list = [
            self._sample_3d_logits_at_zyx(ink_logits, uv_zyx + off * uv_normals_zyx)
            for off in recto_offs
        ]
        # Smooth-max across the 5 recto offsets matching flattened evaluation
        stacked = torch.stack(samples_list, dim=-1)  # (B, N, 5)
        tau = max(float(self.uv_smooth_max_tau), 0.05)
        recto_logit = tau * torch.logsumexp(stacked / tau, dim=-1)  # (B, N)
        center_logit = samples_list[2]  # d = 0.0

        raw_t = uv_ink_target.float()
        valid_f = uv_valid.float()
        if self.calibrate_targets:
            cal_t, conf_w = calibrate_ink_targets(
                raw_t, low_floor=self.low_floor, high_ceil=self.high_ceil, mid_weight=self.mid_weight
            )
            if is_curated is not None:
                cur_b = is_curated.to(device=device, dtype=torch.bool).view(B, 1)
                tgt = torch.where(cur_b, raw_t, cal_t)
                eff_v = torch.where(cur_b, valid_f, valid_f * conf_w)
            else:
                tgt = cal_t
                eff_v = valid_f * conf_w
        else:
            tgt = raw_t
            eff_v = valid_f

        # 1. Direct Recto Projection BCE
        if self.uv_proj_bce_weight > 0.0:
            pw = torch.tensor(self.pos_weight, device=device, dtype=torch.float32)
            bce = F.binary_cross_entropy_with_logits(recto_logit, tgt, pos_weight=pw, reduction="none")
            denom = eff_v.sum(dim=1)
            has_v = denom > 0
            if torch.any(has_v):
                out["uv_proj_bce"] = ((bce * eff_v).sum(dim=1)[has_v] / denom[has_v].clamp_min(1.0)).mean()
            else:
                out["uv_proj_bce"] = zero

        # 2. Within-sheet Local Tile Ranking Loss (directly attacks stroke-vs-papyrus FPs!)
        if self.uv_local_rank_weight > 0.0:
            rank_terms: list[torch.Tensor] = []
            for b in range(B):
                vb = eff_v[b] >= 0.85
                if int(vb.sum().item()) < 2:
                    continue
                rl = recto_logit[b][vb]
                tg = tgt[b][vb]
                tid = uv_tile_id[b][vb]
                pos_m = tg >= 0.75
                neg_m = tg <= 0.25
                if not (torch.any(pos_m) and torch.any(neg_m)):
                    continue
                uniq_tiles = torch.unique(tid[pos_m])
                for t_val in uniq_tiles:
                    tm = tid == t_val
                    pl = rl[tm & pos_m]
                    nl = rl[tm & neg_m]
                    if pl.numel() == 0 or nl.numel() == 0:
                        continue
                    # Cap pairwise matrix cleanly to <= 64 hard positives x 64 hard negatives per tile
                    if pl.numel() > 64:
                        pl = torch.topk(pl, k=64, largest=False).values
                    if nl.numel() > 64:
                        nl = torch.topk(nl, k=64, largest=True).values
                    diff = pl.unsqueeze(1) - nl.unsqueeze(0)  # (P, N)
                    rank_terms.append(F.softplus(self.uv_rank_margin - diff).mean())
            out["uv_local_rank"] = torch.stack(rank_terms).mean() if rank_terms else zero

        # 3. Positive Normal Depth Margin Loss (center recto > safe offsheet on positive ink only!)
        if self.uv_depth_margin_weight > 0.0:
            off_m_logits = self._sample_3d_logits_at_zyx(ink_logits, uv_zyx - 4.5 * uv_normals_zyx)
            off_p_logits = self._sample_3d_logits_at_zyx(ink_logits, uv_zyx + 4.5 * uv_normals_zyx)
            if offsheet_safe_mask is not None:
                sm_f = offsheet_safe_mask.float()
                safe_m = self._sample_3d_logits_at_zyx(sm_f, uv_zyx - 4.5 * uv_normals_zyx) >= 0.5
                safe_p = self._sample_3d_logits_at_zyx(sm_f, uv_zyx + 4.5 * uv_normals_zyx) >= 0.5
            else:
                safe_m = torch.ones_like(off_m_logits, dtype=torch.bool)
                safe_p = torch.ones_like(off_p_logits, dtype=torch.bool)
            pos_pts = (eff_v >= 0.85) & (tgt >= 0.75)
            m_mask = pos_pts & safe_m
            p_mask = pos_pts & safe_p
            d_terms: list[torch.Tensor] = []
            if torch.any(m_mask):
                d_terms.append(F.softplus(self.uv_depth_margin - (center_logit[m_mask] - off_m_logits[m_mask])).mean())
            if torch.any(p_mask):
                d_terms.append(F.softplus(self.uv_depth_margin - (center_logit[p_mask] - off_p_logits[p_mask])).mean())
            out["uv_depth_margin"] = torch.stack(d_terms).mean() if d_terms else zero

        return out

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
        ink_loss_weight: torch.Tensor | None = None,
        source_weight: torch.Tensor | None = None,
        uv_batch: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ink_logits = outputs["ink_logits"].float()
        probs = torch.sigmoid(ink_logits)
        dims = tuple(range(1, ink_logits.ndim))

        # On-sheet supervised voxels (strictly ink_mask >= 0.9; off-sheet handled separately below)
        on_sheet = (ink_mask >= 0.9).float()
        raw_t = ink_target.float()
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

        # Preserve separate normal-distance Gaussian loss weighting without discarding valid voxels
        if ink_loss_weight is not None:
            lw = ink_loss_weight.float().clamp(0.0, 1.0)
            eff_mask = eff_mask * torch.where(on_sheet > 0.5, lw.clamp_min(1e-3), torch.zeros_like(lw))

        # FP32 per-example normalized Focal-weighted BCE strictly on calibrated supervised on-sheet voxels
        pw = torch.tensor(self.pos_weight, device=ink_logits.device, dtype=torch.float32)
        bce_raw = F.binary_cross_entropy_with_logits(ink_logits, target, pos_weight=pw, reduction="none")
        if self.focal_gamma > 0.0:
            focal_w = torch.abs(probs.detach() - target).pow(self.focal_gamma)
            bce_raw = bce_raw * (0.25 + 0.75 * focal_w)
        ink_bce = self._masked_batch_mean(bce_raw, eff_mask, source_weight=source_weight)

        # FP32 per-example normalized Soft Tversky / Dice over positive-containing samples
        tp_b = (probs * target * eff_mask).sum(dim=dims)
        fp_b = (probs * (1.0 - target) * eff_mask).sum(dim=dims)
        fn_b = ((1.0 - probs) * target * eff_mask).sum(dim=dims)
        pos_b = (target * eff_mask).sum(dim=dims)
        has_pos = pos_b >= 1.0
        if torch.any(has_pos):
            tversky_b = 1.0 - (tp_b + 1.0) / (tp_b + self.tversky_alpha * fp_b + self.tversky_beta * fn_b + 1.0)
            if source_weight is not None:
                sw = source_weight.to(device=ink_logits.device, dtype=torch.float32).view(-1)[has_pos]
                ink_dice = (tversky_b[has_pos] * sw).sum() / sw.sum().clamp_min(1e-6)
            else:
                ink_dice = tversky_b[has_pos].mean()
        else:
            ink_dice = ink_logits.sum() * 0.0

        total = self.ink_bce_weight * ink_bce + self.ink_dice_weight * ink_dice
        metrics: dict[str, float] = {
            "ink_bce": float(ink_bce.detach().item()),
            "ink_dice": float(ink_dice.detach().item()),
        }

        # Optional 3D masked spatial gradient loss (FP32 per-example normalized; off by default)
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

        # FP32 per-example normalized anti-bleeding penalty on neighbor-safe off-sheet guard band
        if offsheet_neg_mask is not None and self.offsheet_bleed_weight > 0:
            guard_m = offsheet_neg_mask.float()
            if guard_m.sum() > 0:
                zero_t = torch.zeros_like(ink_logits)
                bleed_raw = F.binary_cross_entropy_with_logits(ink_logits, zero_t, reduction="none")
                bleed_bce = self._masked_batch_mean(bleed_raw, guard_m, source_weight=source_weight)
                total = total + self.offsheet_bleed_weight * bleed_bce
                metrics["offsheet_bleed"] = float(bleed_bce.detach().item())

        # FP32 per-example normalized exterior air negative supervision
        if air_neg_mask is not None and self.air_neg_weight > 0:
            air_m = air_neg_mask.float()
            if air_m.sum() > 0:
                zero_t = torch.zeros_like(ink_logits)
                air_raw = F.binary_cross_entropy_with_logits(ink_logits, zero_t, reduction="none")
                air_bce = self._masked_batch_mean(air_raw, air_m, source_weight=source_weight)
                total = total + self.air_neg_weight * air_bce
                metrics["air_neg"] = float(air_bce.detach().item())

        # FP32 per-example normalized masked auxiliary recto surface supervision
        if surface_target is not None and "surface_logits" in outputs and self.surface_loss_weight > 0:
            surf_logits = outputs["surface_logits"].float()
            surf_probs = torch.sigmoid(surf_logits)
            surf_t = surface_target.float()
            sm = surface_mask.float() if surface_mask is not None else torch.ones_like(surf_logits)
            sm_sum_b = sm.sum(dim=dims)
            valid_s = sm_sum_b > 0
            if torch.any(valid_s):
                surf_bce_raw = F.binary_cross_entropy_with_logits(surf_logits, surf_t, reduction="none")
                surf_bce = self._masked_batch_mean(surf_bce_raw, sm, source_weight=source_weight)
                s_inter_b = (surf_probs * surf_t * sm).sum(dim=dims)
                s_denom_b = ((surf_probs + surf_t) * sm).sum(dim=dims)
                surf_dice_b = 1.0 - (2.0 * s_inter_b + 1.0) / (s_denom_b + 1.0)
                surf_dice = surf_dice_b[valid_s].mean()
                surf_loss = 0.5 * (surf_bce + surf_dice)
                total = total + self.surface_loss_weight * surf_loss
                metrics["surf_loss"] = float(surf_loss.detach().item())

        # Direct differentiable recto projection + within-sheet ranking + normal depth margin losses
        if uv_batch is not None and (
            self.uv_proj_bce_weight > 0.0
            or self.uv_local_rank_weight > 0.0
            or self.uv_depth_margin_weight > 0.0
        ):
            uv_losses = self._compute_direct_recto_losses(
                ink_logits=ink_logits,
                uv_zyx=uv_batch["uv_zyx"],
                uv_normals_zyx=uv_batch["uv_normals_zyx"],
                uv_ink_target=uv_batch["uv_ink_target"],
                uv_tile_id=uv_batch["uv_tile_id"],
                uv_valid=uv_batch["uv_valid"],
                offsheet_safe_mask=offsheet_neg_mask,
                is_curated=is_curated,
            )
            if "uv_proj_bce" in uv_losses:
                total = total + self.uv_proj_bce_weight * uv_losses["uv_proj_bce"]
                metrics["uv_proj_bce"] = float(uv_losses["uv_proj_bce"].detach().item())
            if "uv_local_rank" in uv_losses:
                total = total + self.uv_local_rank_weight * uv_losses["uv_local_rank"]
                metrics["uv_local_rank"] = float(uv_losses["uv_local_rank"].detach().item())
            if "uv_depth_margin" in uv_losses:
                total = total + self.uv_depth_margin_weight * uv_losses["uv_depth_margin"]
                metrics["uv_depth_margin"] = float(uv_losses["uv_depth_margin"].detach().item())

        metrics["total"] = float(total.detach().item())
        return total, metrics
