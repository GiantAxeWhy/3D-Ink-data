"""Calibrated sheet-localized masked losses for 3D volumetric ink detection (Round 3 -> Round 9).

Key capabilities & Round 9 P0 root-cause fixes:
1. Reference-normalized sample weighting (`source_weight / source_weight_ref`): fixes the Round 8
   `batch_size=1` cancellation bug where dividing by `sw_v.sum()` inside each micro-batch made
   `source_weight` identically cancel to `1.0`. Applied uniformly across ALL loss terms.
2. Per-`label_kind` loss multipliers (`0=curated`, `1=dual_reader`, `2=single_teacher`): prevents
   pseudo-label boundary noise from contaminating `edge_grad` / hard-mined `uv_local_rank`.
3. Continuous dual-reader confidence (`calibrate_continuous_confidence`): uses smooth ramp plus
   explicit reader disagreement decay `exp(-(d / 0.22)^2)` instead of crushing `[0.45, 0.64]` weak
   ink to `0.12`.
4. Split UV supervision (`uv_bce_*` natural distribution with `pos_weight=1.0`, `uv_rank_*`
   stratified with label-kind hard-mining ratio) + unbiased probability-space smooth-max projection
   (eliminates the `+0.4024` logit LSE constant bias).
5. Fail-closed `has_valid_m7` gating + explicit `±4.5` voxel crop-interior boundary check: strictly
   zeroes `offsheet_bleed` and `uv_depth_margin` on scrolls lacking `surface-m7` neighbor protection.
6. Optional `decoder_aux_weight` / `decoder_blank_weight` to resolve `decoder + shortcut`
   unidentifiability on `640k` branch fine-tuning.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

LABEL_KIND_CURATED = 0
LABEL_KIND_DUAL_READER = 1
LABEL_KIND_SINGLE_TEACHER = 2

LABEL_KIND_STR_TO_ID: dict[str, int] = {
    "curated_zarr": LABEL_KIND_CURATED,
    "curated": LABEL_KIND_CURATED,
    "dual_reader_tif": LABEL_KIND_DUAL_READER,
    "dual_reader": LABEL_KIND_DUAL_READER,
    "atlas_dual_reader": LABEL_KIND_DUAL_READER,
    "teacher_tif": LABEL_KIND_SINGLE_TEACHER,
    "single_teacher": LABEL_KIND_SINGLE_TEACHER,
}

DEFAULT_ROUND9_LABEL_KIND_CONFIG: dict[int, dict[str, float]] = {
    LABEL_KIND_CURATED: {
        "ink_bce": 1.00,
        "ink_dice": 0.75,
        "pos_weight": 1.25,
        "tversky_alpha": 0.60,
        "tversky_beta": 0.40,
        "focal_gamma": 1.00,
        "edge_grad": 0.10,
        "uv_proj_bce": 0.40,
        "uv_local_rank": 0.20,
        "uv_depth_margin": 0.12,
        "offsheet_bleed": 0.55,
        "air_neg": 0.30,
        "surface_loss": 0.40,
        "rank_hard_frac": 1.00,
    },
    LABEL_KIND_DUAL_READER: {
        "ink_bce": 1.00,
        "ink_dice": 0.50,
        "pos_weight": 1.20,
        "tversky_alpha": 0.55,
        "tversky_beta": 0.45,
        "focal_gamma": 0.50,
        "edge_grad": 0.00,
        "uv_proj_bce": 0.25,
        "uv_local_rank": 0.08,
        "uv_depth_margin": 0.08,
        "offsheet_bleed": 0.50,
        "air_neg": 0.30,
        "surface_loss": 0.40,
        "rank_hard_frac": 0.25,
    },
    LABEL_KIND_SINGLE_TEACHER: {
        "ink_bce": 1.00,
        "ink_dice": 0.35,
        "pos_weight": 1.10,
        "tversky_alpha": 0.55,
        "tversky_beta": 0.45,
        "focal_gamma": 0.50,
        "edge_grad": 0.00,
        "uv_proj_bce": 0.10,
        "uv_local_rank": 0.00,
        "uv_depth_margin": 0.00,
        "offsheet_bleed": 0.35,
        "air_neg": 0.30,
        "surface_loss": 0.35,
        "rank_hard_frac": 0.00,
    },
}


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


def calibrate_continuous_confidence(
    ink_target: torch.Tensor,
    reader_disagreement: torch.Tensor | None = None,
    *,
    low_floor: float = 0.25,
    high_ceil: float = 0.65,
    min_conf: float = 0.30,
    power: float = 1.5,
    disagree_sigma: float = 0.22,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuous dual-reader confidence curve preserving agreed weak ink while down-weighting conflict.

    Formula:
      `y = clip((m - low_floor) / (high_ceil - low_floor), 0, 1)`
      `w_conf = (min_conf + (1 - min_conf) * |2y - 1|^power) * exp(-(d / disagree_sigma)^2)`
    """
    span = max(high_ceil - low_floor, 1e-4)
    cal = ((ink_target.float() - low_floor) / span).clamp(0.0, 1.0)
    conf_w = float(min_conf) + (1.0 - float(min_conf)) * torch.abs(2.0 * cal - 1.0).pow(float(power))
    if reader_disagreement is not None:
        d = reader_disagreement.to(device=cal.device, dtype=torch.float32).clamp_min(0.0)
        sig = max(float(disagree_sigma), 1e-4)
        conf_w = conf_w * torch.exp(-((d / sig) ** 2))
    return cal, conf_w.clamp(0.0, 1.0)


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
        # Round 9 root-cause upgrades (backward-compatible defaults!)
        source_weight_ref: float = 1.0,
        use_continuous_confidence: bool = False,
        conf_min: float = 0.30,
        conf_power: float = 1.5,
        conf_disagree_sigma: float = 0.22,
        use_label_kind_overrides: bool = False,
        label_kind_config: dict[int, dict[str, float]] | None = None,
        uv_proj_mode: str = "logit_lse",
        uv_prob_tau: float = 0.08,
        uv_bce_pos_weight: float | None = None,
        require_valid_m7_for_offsheet: bool = False,
        decoder_aux_weight: float = 0.0,
        decoder_blank_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.ink_bce_weight = float(ink_bce_weight)
        self.ink_dice_weight = float(ink_dice_weight)
        self.pos_weight = float(pos_weight)
        self.focal_gamma = float(focal_gamma)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.edge_grad_weight = float(edge_grad_weight)
        self.calibrate_targets = bool(calibrate_targets)
        self.low_floor = float(low_floor)
        self.high_ceil = float(high_ceil)
        self.mid_weight = float(mid_weight)
        self.offsheet_bleed_weight = float(offsheet_bleed_weight)
        self.air_neg_weight = float(air_neg_weight)
        self.surface_loss_weight = float(surface_loss_weight)
        self.uv_proj_bce_weight = float(uv_proj_bce_weight)
        self.uv_local_rank_weight = float(uv_local_rank_weight)
        self.uv_depth_margin_weight = float(uv_depth_margin_weight)
        self.uv_rank_margin = float(uv_rank_margin)
        self.uv_depth_margin = float(uv_depth_margin)
        self.uv_smooth_max_tau = float(uv_smooth_max_tau)

        self.source_weight_ref = max(float(source_weight_ref), 1e-6)
        self.use_continuous_confidence = bool(use_continuous_confidence)
        self.conf_min = float(conf_min)
        self.conf_power = float(conf_power)
        self.conf_disagree_sigma = float(conf_disagree_sigma)
        self.use_label_kind_overrides = bool(use_label_kind_overrides)
        raw_lk = label_kind_config if label_kind_config is not None else DEFAULT_ROUND9_LABEL_KIND_CONFIG
        self.label_kind_config: dict[int, dict[str, float]] = {
            int(k): {str(tk): float(tv) for tk, tv in v.items()}
            for k, v in copy.deepcopy(raw_lk).items()
        }
        if uv_proj_mode not in ("logit_lse", "prob_smoothmax", "hard_max"):
            raise ValueError(f"Unsupported uv_proj_mode={uv_proj_mode!r}")
        self.uv_proj_mode = uv_proj_mode
        self.uv_prob_tau = max(float(uv_prob_tau), 0.01)
        self.uv_bce_pos_weight = float(uv_bce_pos_weight) if uv_bce_pos_weight is not None else None
        self.require_valid_m7_for_offsheet = bool(require_valid_m7_for_offsheet)
        self.decoder_aux_weight = float(decoder_aux_weight)
        self.decoder_blank_weight = float(decoder_blank_weight)

    def _sample_multipliers(
        self,
        B: int,
        device: torch.device,
        source_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return fixed-reference multipliers `w_i / w_ref` (never self-canceling at `B=1`!)."""
        if source_weight is None:
            return torch.ones((B,), device=device, dtype=torch.float32)
        sw = source_weight.to(device=device, dtype=torch.float32).view(B)
        return sw / self.source_weight_ref

    def _per_sample_lk_param(
        self,
        key: str,
        default_val: float,
        B: int,
        device: torch.device,
        label_kind: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.use_label_kind_overrides or label_kind is None:
            return torch.full((B,), float(default_val), device=device, dtype=torch.float32)
        lk_cpu = label_kind.detach().view(B).tolist()
        vals = [
            float(self.label_kind_config.get(int(k), {}).get(key, default_val))
            for k in lk_cpu
        ]
        return torch.tensor(vals, device=device, dtype=torch.float32)

    @staticmethod
    def _reduce_per_sample(
        per_sample: torch.Tensor,
        valid: torch.Tensor,
        sample_mult: torch.Tensor,
    ) -> torch.Tensor:
        """Mean of `per_sample[i] * sample_mult[i]` over `valid` entries (no division by `sample_mult.sum()`!)."""
        if not torch.any(valid):
            return per_sample.sum() * 0.0
        return (per_sample[valid] * sample_mult[valid]).mean()

    def _masked_batch_mean(
        self,
        loss_per_voxel: torch.Tensor,
        mask: torch.Tensor,
        source_weight: torch.Tensor | None = None,
        extra_sample_mult: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FP32 per-sample `[B]` masked mean scaled by fixed-reference `w_i / w_ref`."""
        lv = loss_per_voxel.float()
        m = mask.float()
        B = lv.shape[0]
        dims = tuple(range(1, lv.ndim))
        m_sum = m.sum(dim=dims)
        valid = m_sum > 0
        if not torch.any(valid):
            return lv.sum() * 0.0
        per_sample = (lv * m).sum(dim=dims) / m_sum.clamp_min(1.0)
        mult = self._sample_multipliers(B, lv.device, source_weight)
        if extra_sample_mult is not None:
            mult = mult * extra_sample_mult.to(device=lv.device, dtype=torch.float32).view(B)
        return self._reduce_per_sample(per_sample, valid, mult)

    @staticmethod
    def _sample_3d_logits_at_zyx(
        logits_5d: torch.Tensor,
        zyx_b_n_3: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable trilinear `grid_sample` (`align_corners=False`) at crop-local `(z, y, x)`."""
        B, _, D, H, W = logits_5d.shape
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

    @staticmethod
    def _in_crop_interior(zyx_b_n_3: torch.Tensor, shape_dhw: tuple[int, int, int]) -> torch.Tensor:
        """Strict crop-interior bounds check so `padding_mode='border'` never fabricates border values."""
        D, H, W = shape_dhw
        return (
            (zyx_b_n_3[..., 0] >= 0.0) & (zyx_b_n_3[..., 0] <= float(D - 1))
            & (zyx_b_n_3[..., 1] >= 0.0) & (zyx_b_n_3[..., 1] <= float(H - 1))
            & (zyx_b_n_3[..., 2] >= 0.0) & (zyx_b_n_3[..., 2] <= float(W - 1))
        )

    def _calibrate_targets(
        self,
        raw_t: torch.Tensor,
        base_mask: torch.Tensor,
        *,
        is_curated: torch.Tensor | None = None,
        reader_disagreement: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.calibrate_targets:
            return raw_t, base_mask
        if self.use_continuous_confidence:
            cal_t, conf_w = calibrate_continuous_confidence(
                raw_t,
                reader_disagreement=reader_disagreement,
                low_floor=self.low_floor,
                high_ceil=self.high_ceil,
                min_conf=self.conf_min,
                power=self.conf_power,
                disagree_sigma=self.conf_disagree_sigma,
            )
        else:
            cal_t, conf_w = calibrate_ink_targets(
                raw_t,
                low_floor=self.low_floor,
                high_ceil=self.high_ceil,
                mid_weight=self.mid_weight,
            )
        if is_curated is not None:
            cur_view = is_curated.to(device=raw_t.device, dtype=torch.bool).view(
                raw_t.shape[0], *([1] * (raw_t.ndim - 1))
            )
            tgt = torch.where(cur_view, raw_t, cal_t)
            eff = torch.where(cur_view, base_mask, base_mask * conf_w)
            return tgt, eff
        return cal_t, base_mask * conf_w

    def _project_recto_logit(
        self,
        ink_logits: torch.Tensor,
        uv_zyx: torch.Tensor,
        uv_normals_zyx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(recto_logit, center_logit)` across `[-1.5, -0.75, 0, +0.75, +1.5]`."""
        recto_offs = (-1.5, -0.75, 0.0, 0.75, 1.5)
        center_logit = self._sample_3d_logits_at_zyx(ink_logits, uv_zyx)

        if self.uv_proj_mode == "prob_smoothmax":
            probs_5d = torch.sigmoid(ink_logits.float())
            p_list = [
                self._sample_3d_logits_at_zyx(probs_5d, uv_zyx + off * uv_normals_zyx)
                for off in recto_offs
            ]
            p_stack = torch.stack(p_list, dim=-1)  # (B, N, 5)
            attn = torch.softmax(p_stack / self.uv_prob_tau, dim=-1)
            p_recto = (attn * p_stack).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            return torch.logit(p_recto), center_logit

        if self.uv_proj_mode == "hard_max":
            probs_5d = torch.sigmoid(ink_logits.float())
            p_list = [
                self._sample_3d_logits_at_zyx(probs_5d, uv_zyx + off * uv_normals_zyx)
                for off in recto_offs
            ]
            p_recto = torch.stack(p_list, dim=-1).max(dim=-1).values.clamp(1e-6, 1.0 - 1e-6)
            return torch.logit(p_recto), center_logit

        # Legacy logit logsumexp smooth-max
        l_list = [
            center_logit if off == 0.0 else self._sample_3d_logits_at_zyx(ink_logits, uv_zyx + off * uv_normals_zyx)
            for off in recto_offs
        ]
        stacked = torch.stack(l_list, dim=-1)
        tau = max(self.uv_smooth_max_tau, 0.05)
        recto_logit = tau * torch.logsumexp(stacked / tau, dim=-1)
        return recto_logit, center_logit

    @staticmethod
    def _select_rank_subset(
        vals: torch.Tensor,
        *,
        k: int,
        largest: bool,
        hard_frac: float,
    ) -> torch.Tensor:
        """Select up to `k` entries mixing `hard_frac` hardest + `(1 - hard_frac)` random."""
        n = int(vals.numel())
        if n <= k:
            return vals
        hf = max(0.0, min(1.0, float(hard_frac)))
        if hf >= 0.999:
            return torch.topk(vals, k=k, largest=largest).values
        if hf <= 1e-6:
            perm = torch.randperm(n, device=vals.device)[:k]
            return vals[perm]
        k_hard = min(n, max(1, int(round(k * hf))))
        k_rand = min(n - k_hard, k - k_hard)
        order = torch.argsort(vals, descending=largest)
        hard_sel = vals[order[:k_hard]]
        if k_rand <= 0:
            return hard_sel
        rest = vals[order[k_hard:]]
        rperm = torch.randperm(rest.numel(), device=vals.device)[:k_rand]
        return torch.cat([hard_sel, rest[rperm]], dim=0)

    def _compute_direct_recto_losses(
        self,
        ink_logits: torch.Tensor,
        uv_batch: dict[str, torch.Tensor],
        *,
        offsheet_safe_mask: torch.Tensor | None = None,
        has_valid_m7: torch.Tensor | None = None,
        is_curated: torch.Tensor | None = None,
        label_kind: torch.Tensor | None = None,
        source_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Direct differentiable recto BCE (natural prior) + within-tile ranking + safe normal depth margin."""
        out: dict[str, torch.Tensor] = {}
        B, _, D, H, W = ink_logits.shape
        device = ink_logits.device
        zero = ink_logits.float().sum() * 0.0
        src_mult = self._sample_multipliers(B, device, source_weight)

        # Resolve per-sample UV weights (supports per-label-kind overrides cleanly!)
        w_bce_b = self._per_sample_lk_param("uv_proj_bce", self.uv_proj_bce_weight, B, device, label_kind)
        w_rank_b = self._per_sample_lk_param("uv_local_rank", self.uv_local_rank_weight, B, device, label_kind)
        w_dep_b = self._per_sample_lk_param("uv_depth_margin", self.uv_depth_margin_weight, B, device, label_kind)
        hard_frac_b = self._per_sample_lk_param("rank_hard_frac", 1.0, B, device, label_kind)

        # Resolve natural-prior BCE sample set vs stratified Rank/Depth sample set
        has_split_bce = "uv_bce_zyx" in uv_batch
        has_split_rank = "uv_rank_zyx" in uv_batch
        has_legacy_uv = "uv_zyx" in uv_batch

        # 1. Direct Recto Projection BCE (natural prior when split, pos_weight=1.0 in R9!)
        if bool(torch.any(w_bce_b > 0.0)) and (has_split_bce or has_legacy_uv):
            bce_zyx = uv_batch["uv_bce_zyx"] if has_split_bce else uv_batch["uv_zyx"]
            bce_nrm = uv_batch["uv_bce_normals_zyx"] if has_split_bce else uv_batch["uv_normals_zyx"]
            bce_tgt_raw = uv_batch["uv_bce_ink_target"] if has_split_bce else uv_batch["uv_ink_target"]
            bce_val = uv_batch["uv_bce_valid"] if has_split_bce else uv_batch["uv_valid"]
            bce_dis = uv_batch.get("uv_bce_disagree") if has_split_bce else uv_batch.get("uv_disagree")
            recto_logit_bce, _ = self._project_recto_logit(ink_logits, bce_zyx, bce_nrm)
            # Check strict interior bounds for ±1.5 recto offsets
            in_b = self._in_crop_interior(bce_zyx - 1.5 * bce_nrm, (D, H, W)) & self._in_crop_interior(
                bce_zyx + 1.5 * bce_nrm, (D, H, W)
            )
            valid_f = (bce_val.bool() & in_b).float()
            tgt_bce, eff_bce = self._calibrate_targets(
                bce_tgt_raw.float(), valid_f, is_curated=is_curated, reader_disagreement=bce_dis
            )
            if self.uv_bce_pos_weight is not None:
                pw_b = torch.full((B, 1), self.uv_bce_pos_weight, device=device, dtype=torch.float32)
            else:
                pw_b = self._per_sample_lk_param("pos_weight", self.pos_weight, B, device, label_kind).view(B, 1)
            bce_raw = F.binary_cross_entropy_with_logits(recto_logit_bce, tgt_bce, pos_weight=pw_b, reduction="none")
            denom = eff_bce.sum(dim=1)
            has_v = (denom > 0) & (w_bce_b > 0.0)
            if torch.any(has_v):
                per_s = (bce_raw * eff_bce).sum(dim=1) / denom.clamp_min(1.0)
                out["uv_proj_bce_weighted"] = self._reduce_per_sample(per_s, has_v, src_mult * w_bce_b)
                out["uv_proj_bce_raw"] = per_s[has_v].mean().detach()
            else:
                out["uv_proj_bce_weighted"] = zero
                out["uv_proj_bce_raw"] = zero

        # Resolve stratified UV sample set for Rank & Depth
        need_rk_or_dep = bool(torch.any(w_rank_b > 0.0) or torch.any(w_dep_b > 0.0))
        if not need_rk_or_dep or not (has_split_rank or has_legacy_uv):
            return out

        if has_split_rank:
            rk_zyx = uv_batch["uv_rank_zyx"]
            rk_nrm = uv_batch["uv_rank_normals_zyx"]
            rk_tgt_raw = uv_batch["uv_rank_ink_target"]
            rk_tid = uv_batch["uv_rank_tile_id"]
            rk_val = uv_batch["uv_rank_valid"]
            rk_dis = uv_batch.get("uv_rank_disagree")
        else:
            rk_zyx = uv_batch["uv_zyx"]
            rk_nrm = uv_batch["uv_normals_zyx"]
            rk_tgt_raw = uv_batch["uv_ink_target"]
            rk_tid = uv_batch["uv_tile_id"]
            rk_val = uv_batch["uv_valid"]
            rk_dis = uv_batch.get("uv_disagree")

        recto_logit_rk, center_logit_rk = self._project_recto_logit(ink_logits, rk_zyx, rk_nrm)
        in_rk = self._in_crop_interior(rk_zyx - 1.5 * rk_nrm, (D, H, W)) & self._in_crop_interior(
            rk_zyx + 1.5 * rk_nrm, (D, H, W)
        )
        tgt_rk, eff_rk = self._calibrate_targets(
            rk_tgt_raw.float(), (rk_val.bool() & in_rk).float(), is_curated=is_curated, reader_disagreement=rk_dis
        )
        conf_thr = 0.55 if self.use_continuous_confidence else 0.85

        # 2. Within-sheet Local Tile Ranking Loss (hard mining for curated, random-dominant for dual-reader, off for single-teacher)
        if bool(torch.any(w_rank_b > 0.0)):
            per_s_rank: list[torch.Tensor] = []
            valid_rank: list[bool] = []
            for b in range(B):
                if float(w_rank_b[b].item()) <= 0.0:
                    per_s_rank.append(zero)
                    valid_rank.append(False)
                    continue
                vb = eff_rk[b] >= conf_thr
                if int(vb.sum().item()) < 2:
                    per_s_rank.append(zero)
                    valid_rank.append(False)
                    continue
                rl = recto_logit_rk[b][vb]
                tg = tgt_rk[b][vb]
                tid = rk_tid[b][vb]
                pos_m = tg >= 0.70 if self.use_continuous_confidence else (tg >= 0.75)
                neg_m = tg <= 0.25
                if not (torch.any(pos_m) and torch.any(neg_m)):
                    per_s_rank.append(zero)
                    valid_rank.append(False)
                    continue
                hf = float(hard_frac_b[b].item())
                tile_terms: list[torch.Tensor] = []
                for t_val in torch.unique(tid[pos_m]):
                    tm = tid == t_val
                    pl = rl[tm & pos_m]
                    nl = rl[tm & neg_m]
                    if pl.numel() == 0 or nl.numel() == 0:
                        continue
                    pl = self._select_rank_subset(pl, k=64, largest=False, hard_frac=hf)
                    nl = self._select_rank_subset(nl, k=64, largest=True, hard_frac=hf)
                    diff = pl.unsqueeze(1) - nl.unsqueeze(0)
                    tile_terms.append(F.softplus(self.uv_rank_margin - diff).mean())
                if tile_terms:
                    per_s_rank.append(torch.stack(tile_terms).mean())
                    valid_rank.append(True)
                else:
                    per_s_rank.append(zero)
                    valid_rank.append(False)
            if any(valid_rank):
                ps_t = torch.stack(per_s_rank)
                vr_t = torch.tensor(valid_rank, device=device, dtype=torch.bool)
                out["uv_local_rank_weighted"] = self._reduce_per_sample(ps_t, vr_t, src_mult * w_rank_b)
                out["uv_local_rank_raw"] = ps_t[vr_t].mean().detach()
            else:
                out["uv_local_rank_weighted"] = zero
                out["uv_local_rank_raw"] = zero

        # 3. Positive Normal Depth Margin Loss (STRICT ±4.5 interior bounds + FAIL-CLOSED M7 safety!)
        if bool(torch.any(w_dep_b > 0.0)):
            if has_valid_m7 is not None:
                m7_ok = has_valid_m7.to(device=device, dtype=torch.bool).view(B)
            elif self.require_valid_m7_for_offsheet:
                m7_ok = torch.zeros((B,), device=device, dtype=torch.bool)
            else:
                m7_ok = torch.ones((B,), device=device, dtype=torch.bool)

            pts_m = rk_zyx - 4.5 * rk_nrm
            pts_p = rk_zyx + 4.5 * rk_nrm
            in_m = self._in_crop_interior(pts_m, (D, H, W))
            in_p = self._in_crop_interior(pts_p, (D, H, W))

            off_m_logits = self._sample_3d_logits_at_zyx(ink_logits, pts_m)
            off_p_logits = self._sample_3d_logits_at_zyx(ink_logits, pts_p)

            if offsheet_safe_mask is not None:
                sm_f = offsheet_safe_mask.float()
                safe_m = (self._sample_3d_logits_at_zyx(sm_f, pts_m) >= 0.5) & in_m & m7_ok.view(B, 1)
                safe_p = (self._sample_3d_logits_at_zyx(sm_f, pts_p) >= 0.5) & in_p & m7_ok.view(B, 1)
            elif self.require_valid_m7_for_offsheet:
                # Fail closed: never assume offsheet is safe when mask is missing!
                safe_m = torch.zeros_like(off_m_logits, dtype=torch.bool)
                safe_p = torch.zeros_like(off_p_logits, dtype=torch.bool)
            else:
                safe_m = in_m & m7_ok.view(B, 1)
                safe_p = in_p & m7_ok.view(B, 1)

            pos_pts = (eff_rk >= conf_thr) & (tgt_rk >= (0.70 if self.use_continuous_confidence else 0.75))
            per_s_dep: list[torch.Tensor] = []
            valid_dep: list[bool] = []
            for b in range(B):
                if float(w_dep_b[b].item()) <= 0.0 or not bool(m7_ok[b].item()):
                    per_s_dep.append(zero)
                    valid_dep.append(False)
                    continue
                mm = pos_pts[b] & safe_m[b]
                pm = pos_pts[b] & safe_p[b]
                d_terms: list[torch.Tensor] = []
                if torch.any(mm):
                    d_terms.append(F.softplus(self.uv_depth_margin - (center_logit_rk[b][mm] - off_m_logits[b][mm])).mean())
                if torch.any(pm):
                    d_terms.append(F.softplus(self.uv_depth_margin - (center_logit_rk[b][pm] - off_p_logits[b][pm])).mean())
                if d_terms:
                    per_s_dep.append(torch.stack(d_terms).mean())
                    valid_dep.append(True)
                else:
                    per_s_dep.append(zero)
                    valid_dep.append(False)
            if any(valid_dep):
                ps_d = torch.stack(per_s_dep)
                vd_t = torch.tensor(valid_dep, device=device, dtype=torch.bool)
                out["uv_depth_margin_weighted"] = self._reduce_per_sample(ps_d, vd_t, src_mult * w_dep_b)
                out["uv_depth_margin_raw"] = ps_d[vd_t].mean().detach()
            else:
                out["uv_depth_margin_weighted"] = zero
                out["uv_depth_margin_raw"] = zero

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
        # Round 9 optional tensors (all default None -> 100% backward compatible!)
        has_valid_m7: torch.Tensor | None = None,
        label_kind: torch.Tensor | None = None,
        reader_disagreement: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ink_logits = outputs["ink_logits"].float()
        probs = torch.sigmoid(ink_logits)
        B = ink_logits.shape[0]
        device = ink_logits.device
        dims = tuple(range(1, ink_logits.ndim))
        src_mult = self._sample_multipliers(B, device, source_weight)

        # Infer `is_curated` from `label_kind` if only `label_kind` was passed
        if is_curated is None and label_kind is not None:
            is_curated = label_kind.to(device=device).view(B) == LABEL_KIND_CURATED

        on_sheet = (ink_mask >= 0.9).float()
        target, eff_mask = self._calibrate_targets(
            ink_target.float(),
            on_sheet,
            is_curated=is_curated,
            reader_disagreement=reader_disagreement,
        )

        # Preserve separate normal-distance Gaussian loss weighting without discarding valid voxels
        if ink_loss_weight is not None:
            lw = ink_loss_weight.float().clamp(0.0, 1.0)
            eff_mask = eff_mask * torch.where(on_sheet > 0.5, lw.clamp_min(1e-3), torch.zeros_like(lw))

        # Per-sample label-kind hyperparams (equals scalar defaults when `use_label_kind_overrides=False`)
        w_ink_bce_b = self._per_sample_lk_param("ink_bce", self.ink_bce_weight, B, device, label_kind)
        w_ink_dice_b = self._per_sample_lk_param("ink_dice", self.ink_dice_weight, B, device, label_kind)
        pw_b = self._per_sample_lk_param("pos_weight", self.pos_weight, B, device, label_kind).view(B, *([1] * (ink_logits.ndim - 1)))
        fg_b = self._per_sample_lk_param("focal_gamma", self.focal_gamma, B, device, label_kind).view(B, *([1] * (ink_logits.ndim - 1)))
        ta_b = self._per_sample_lk_param("tversky_alpha", self.tversky_alpha, B, device, label_kind)
        tb_b = self._per_sample_lk_param("tversky_beta", self.tversky_beta, B, device, label_kind)
        w_edge_b = self._per_sample_lk_param("edge_grad", self.edge_grad_weight, B, device, label_kind)
        w_off_b = self._per_sample_lk_param("offsheet_bleed", self.offsheet_bleed_weight, B, device, label_kind)
        w_air_b = self._per_sample_lk_param("air_neg", self.air_neg_weight, B, device, label_kind)
        w_surf_b = self._per_sample_lk_param("surface_loss", self.surface_loss_weight, B, device, label_kind)

        # 1. FP32 per-example Focal-weighted BCE strictly on calibrated supervised on-sheet voxels
        bce_raw = F.binary_cross_entropy_with_logits(ink_logits, target, pos_weight=pw_b, reduction="none")
        if bool(torch.any(fg_b > 0.0)):
            diff_abs = torch.abs(probs.detach() - target).clamp_min(1e-6)
            focal_w = torch.where(fg_b > 0.0, diff_abs.pow(fg_b.clamp_min(0.0)), torch.ones_like(diff_abs))
            bce_raw = torch.where(fg_b > 0.0, bce_raw * (0.25 + 0.75 * focal_w), bce_raw)
        ink_bce_weighted = self._masked_batch_mean(bce_raw, eff_mask, source_weight=source_weight, extra_sample_mult=w_ink_bce_b)
        ink_bce_metric = self._masked_batch_mean(bce_raw, eff_mask, source_weight=None)

        # 2. FP32 per-example Soft Tversky / Dice over positive-containing samples
        tp_b = (probs * target * eff_mask).sum(dim=dims)
        fp_b = (probs * (1.0 - target) * eff_mask).sum(dim=dims)
        fn_b = ((1.0 - probs) * target * eff_mask).sum(dim=dims)
        pos_b = (target * eff_mask).sum(dim=dims)
        has_pos = pos_b >= 1.0
        if torch.any(has_pos):
            tversky_b = 1.0 - (tp_b + 1.0) / (tp_b + ta_b * fp_b + tb_b * fn_b + 1.0)
            ink_dice_weighted = self._reduce_per_sample(tversky_b, has_pos, src_mult * w_ink_dice_b)
            ink_dice_metric = tversky_b[has_pos].mean()
        else:
            ink_dice_weighted = ink_logits.sum() * 0.0
            ink_dice_metric = ink_logits.sum() * 0.0

        total = ink_bce_weighted + ink_dice_weighted
        metrics: dict[str, float] = {
            "ink_bce": float(ink_bce_metric.detach().item()),
            "ink_dice": float(ink_dice_metric.detach().item()),
        }

        # 3. Optional 3D masked spatial gradient loss (curated-only in R9; weighted by source_weight!)
        if bool(torch.any(w_edge_b > 0.0)):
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
            valid_e = (edge_den_b > 0) & (w_edge_b > 0.0)
            if torch.any(valid_e):
                per_s_e = edge_num_b / edge_den_b.clamp_min(1.0)
                edge_weighted = self._reduce_per_sample(per_s_e, valid_e, src_mult * w_edge_b)
                total = total + edge_weighted
                metrics["edge_grad"] = float(per_s_e[valid_e].mean().detach().item())
            else:
                metrics["edge_grad"] = 0.0

        # 4. Off-sheet anti-bleeding penalty (FAIL-CLOSED when M7 is absent in R9!)
        if offsheet_neg_mask is not None and bool(torch.any(w_off_b > 0.0)):
            guard_m = offsheet_neg_mask.float()
            if has_valid_m7 is not None:
                m7_v = has_valid_m7.to(device=device, dtype=torch.float32).view(B, *([1] * (ink_logits.ndim - 1)))
                guard_m = guard_m * m7_v
            elif self.require_valid_m7_for_offsheet:
                guard_m = torch.zeros_like(guard_m)
            if guard_m.sum() > 0:
                zero_t = torch.zeros_like(ink_logits)
                bleed_raw = F.binary_cross_entropy_with_logits(ink_logits, zero_t, reduction="none")
                bleed_weighted = self._masked_batch_mean(
                    bleed_raw, guard_m, source_weight=source_weight, extra_sample_mult=w_off_b
                )
                total = total + bleed_weighted
                metrics["offsheet_bleed"] = float(self._masked_batch_mean(bleed_raw, guard_m).detach().item())
            else:
                metrics["offsheet_bleed"] = 0.0

        # 5. Exterior air negative supervision
        if air_neg_mask is not None and bool(torch.any(w_air_b > 0.0)):
            air_m = air_neg_mask.float()
            if air_m.sum() > 0:
                zero_t = torch.zeros_like(ink_logits)
                air_raw = F.binary_cross_entropy_with_logits(ink_logits, zero_t, reduction="none")
                air_weighted = self._masked_batch_mean(
                    air_raw, air_m, source_weight=source_weight, extra_sample_mult=w_air_b
                )
                total = total + air_weighted
                metrics["air_neg"] = float(self._masked_batch_mean(air_raw, air_m).detach().item())

        # 6. Masked auxiliary recto surface supervision (with source_weight on BOTH BCE and Dice!)
        if surface_target is not None and "surface_logits" in outputs and bool(torch.any(w_surf_b > 0.0)):
            surf_logits = outputs["surface_logits"].float()
            surf_probs = torch.sigmoid(surf_logits)
            surf_t = surface_target.float()
            sm = surface_mask.float() if surface_mask is not None else torch.ones_like(surf_logits)
            sm_sum_b = sm.sum(dim=dims)
            valid_s = (sm_sum_b > 0) & (w_surf_b > 0.0)
            if torch.any(valid_s):
                surf_bce_raw = F.binary_cross_entropy_with_logits(surf_logits, surf_t, reduction="none")
                surf_bce_b = (surf_bce_raw * sm).sum(dim=dims) / sm_sum_b.clamp_min(1.0)
                s_inter_b = (surf_probs * surf_t * sm).sum(dim=dims)
                s_denom_b = ((surf_probs + surf_t) * sm).sum(dim=dims)
                surf_dice_b = 1.0 - (2.0 * s_inter_b + 1.0) / (s_denom_b + 1.0)
                surf_per_b = 0.5 * (surf_bce_b + surf_dice_b)
                surf_weighted = self._reduce_per_sample(surf_per_b, valid_s, src_mult * w_surf_b)
                total = total + surf_weighted
                metrics["surf_loss"] = float(surf_per_b[valid_s].mean().detach().item())

        # 7. Direct differentiable recto projection + within-tile ranking + safe normal depth margin
        uv_any_active = (
            self.uv_proj_bce_weight > 0.0
            or self.uv_local_rank_weight > 0.0
            or self.uv_depth_margin_weight > 0.0
            or self.use_label_kind_overrides
        )
        if uv_batch is not None and uv_any_active:
            uv_losses = self._compute_direct_recto_losses(
                ink_logits=ink_logits,
                uv_batch=uv_batch,
                offsheet_safe_mask=offsheet_neg_mask,
                has_valid_m7=has_valid_m7,
                is_curated=is_curated,
                label_kind=label_kind,
                source_weight=source_weight,
            )
            if "uv_proj_bce_weighted" in uv_losses:
                total = total + uv_losses["uv_proj_bce_weighted"]
                metrics["uv_proj_bce"] = float(uv_losses["uv_proj_bce_raw"].item())
            if "uv_local_rank_weighted" in uv_losses:
                total = total + uv_losses["uv_local_rank_weighted"]
                metrics["uv_local_rank"] = float(uv_losses["uv_local_rank_raw"].item())
            if "uv_depth_margin_weighted" in uv_losses:
                total = total + uv_losses["uv_depth_margin_weighted"]
                metrics["uv_depth_margin"] = float(uv_losses["uv_depth_margin_raw"].item())

        # 8. Optional decoder-branch auxiliary BCE (breaks `decoder + shortcut` shift unidentifiability on 640k!)
        if "decoder_logits" in outputs and (self.decoder_aux_weight > 0.0 or self.decoder_blank_weight > 0.0):
            dec_logits = outputs["decoder_logits"].float()
            if self.decoder_aux_weight > 0.0:
                dec_bce_raw = F.binary_cross_entropy_with_logits(dec_logits, target, reduction="none")
                dec_aux = self._masked_batch_mean(dec_bce_raw, eff_mask, source_weight=source_weight)
                total = total + self.decoder_aux_weight * dec_aux
                metrics["decoder_aux"] = float(dec_aux.detach().item())
            if self.decoder_blank_weight > 0.0:
                blank_m = ((eff_mask >= 0.80) & (target <= 0.05)).float()
                if blank_m.sum() > 0:
                    blank_raw = F.binary_cross_entropy_with_logits(dec_logits, torch.zeros_like(dec_logits), reduction="none")
                    dec_blank = self._masked_batch_mean(blank_raw, blank_m, source_weight=source_weight)
                    total = total + self.decoder_blank_weight * dec_blank
                    metrics["decoder_blank"] = float(dec_blank.detach().item())

        metrics["total"] = float(total.detach().item())
        return total, metrics
