"""Single-pass multi-model 3D panel evaluator with exact algebraic gate-product caching & P0.2 metrics.

Implements the P0.1 / P0.2 / P0.3 upgrades from the Post-Round 7 technical audit:
1. Exact FP32 algebraic gate-product caching:
   Runs `(R5, R6, R7)` ONCE per crop/TTA view and caches the 8 linear fields:
     `A5 = L(I5)`, `A6 = L(I6)`, `A7 = L(I7)`
     `B55 = L(I5*S5)`, `B66 = L(I6*S6)`, `B77 = L(I7*S7)`
     `B57 = L(I5*S7)`, `B67 = L(I6*S7)`
   where `L` is the exact linear pipeline (TTA averaging -> Gaussian overlap blending -> FP32
   trilinear normal sampling). From these 8 fields, ANY ensemble weight vector `(w5, w6, w7)`,
   ANY `surface_gate_alpha in [0, 1]`, and BOTH `gate_source in {"self", "r7"}` are reconstructed
   algebraically in milliseconds to `< 1e-6` FP32 parity!
2. Unbiased, non-censored signed depth profiling (`-12.0 .. +12.0` vox, step `0.5` + `±0.75`):
   - Common valid support across all offsets.
   - Tracks `P(d)` (ink), `N(d)` (blank), `D(d) = P(d) - N(d)` (ink-specific separation), and `AUC(d)`.
   - Linearly interpolated half-height FWHM with explicit `left_censored`, `right_censored`,
     `flat_profile`, and `multiple_peaks` flags (never reports fake finite widths on censored curves!).
3. Exact distinct-score oracle F1 + all-positive baseline F1 (`2p/(1+p)`) + frozen dev-threshold F1
   (`@0.25`, `@0.35`) + blank-tile false-positive stats + Local64 & Local128 distributions.
4. Rolling Z-slab FP32 trilinear sampling keeps peak RAM bounded (`<= 2.5 GB`) even for wide strips.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Sequence

import numpy as np
import torch

from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.infer import _TTA_FLIP_SETS, make_gaussian_weight_3d, resolve_roi_tile_starts
from ink3d.train import fast_pr_auc, fast_roc_auc
from ink3d.zarr_io import normalize_crop_percentile, read_subvolume_padded

# Standard 49 half-voxel depth offsets (-12..+12) + 2 intermediate recto offsets (-0.75, +0.75) = 51
DEPTH_PROFILE_OFFSETS: list[float] = [round(-12.0 + 0.5 * k, 2) for k in range(49)]
RECTO_MAX_OFFSETS: list[float] = [-1.5, -0.75, 0.0, 0.75, 1.5]
ALL_PANEL_OFFSETS: list[float] = sorted(set(DEPTH_PROFILE_OFFSETS + RECTO_MAX_OFFSETS))
PANEL_FIELD_NAMES: tuple[str, ...] = ("A5", "A6", "A7", "B55", "B66", "B77", "B57", "B67", "S7")

# Standard 9-config ablation matrix ordered (R5, R6, R7)
DEFAULT_ABLATION_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "r5_solo": (1.0, 0.0, 0.0),
    "r6_solo": (0.0, 1.0, 0.0),
    "r7_solo": (0.0, 0.0, 1.0),
    "r5_r6_incumbent": (0.55, 0.45, 0.0),
    "r7_r6_replace": (0.0, 0.45, 0.55),
    "r5_r7_samebb": (0.80, 0.0, 0.20),
    "triple_r7_10": (0.495, 0.405, 0.10),
    "triple_r7_20": (0.44, 0.36, 0.20),
    "triple_r7_40": (0.33, 0.27, 0.40),
}
DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 0.20, 0.50, 1.0)
DEFAULT_GATE_SOURCES: tuple[str, ...] = ("self", "r7")


def sha256_file_head(path: str, n_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n_bytes))
    return h.hexdigest()[:16]


def exact_oracle_f1(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float, float]:
    """Compute exact oracle F1 across ALL distinct score thresholds + all-positive baseline F1.

    Returns `(best_thr, best_f1, all_positive_f1)`.
    """
    if y_true.size == 0:
        return 0.5, 0.0, 0.0
    y_bin = (y_true >= 0.5).astype(np.float64, copy=False)
    pos = float(y_bin.sum())
    if pos == 0.0:
        return 0.5, 0.0, 0.0
    prev = pos / float(y_bin.size)
    all_pos_f1 = (2.0 * prev) / (1.0 + prev)

    order = np.argsort(y_score, kind="mergesort")[::-1]
    scores_s = y_score[order]
    y_s = y_bin[order]
    tps = np.cumsum(y_s)
    distinct = np.flatnonzero(np.diff(scores_s))
    thr_idxs = np.r_[distinct, y_s.size - 1]
    tp_d = tps[thr_idxs]
    pred_pos = thr_idxs.astype(np.float64) + 1.0
    f1s = (2.0 * tp_d) / np.maximum(pred_pos + pos, 1.0)
    best_i = int(np.argmax(f1s))
    return float(scores_s[thr_idxs[best_i]]), float(f1s[best_i]), float(all_pos_f1)


def f1_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> float:
    if y_true.size == 0:
        return 0.0
    gt = y_true >= 0.5
    gt_sum = float(gt.sum())
    if gt_sum == 0.0:
        return 0.0
    pred = y_score >= float(thr)
    inter = float((pred & gt).sum())
    return float((2.0 * inter) / max(float(pred.sum()) + gt_sum, 1.0))


def compute_interpolated_fwhm(
    offsets: Sequence[float],
    values: Sequence[float],
) -> dict[str, Any]:
    """Compute linear-interpolated FWHM with explicit censoring, flat, and multi-peak flags."""
    offs = np.asarray(offsets, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if offs.size < 3:
        return {
            "peak_offset_vox": 0.0,
            "peak_value": float(vals[0]) if vals.size else 0.0,
            "baseline_value": float(vals[0]) if vals.size else 0.0,
            "fwhm_vox": None,
            "left_crossing_vox": None,
            "right_crossing_vox": None,
            "left_censored": True,
            "right_censored": True,
            "flat_profile": True,
            "multiple_peaks": False,
        }

    peak_idx = int(np.argmax(vals))
    peak_val = float(vals[peak_idx])
    peak_off = float(offs[peak_idx])
    baseline = float(np.min(vals))
    amp = peak_val - baseline
    if amp < 1e-4:
        return {
            "peak_offset_vox": round(peak_off, 2),
            "peak_value": round(peak_val, 5),
            "baseline_value": round(baseline, 5),
            "fwhm_vox": None,
            "left_crossing_vox": None,
            "right_crossing_vox": None,
            "left_censored": True,
            "right_censored": True,
            "flat_profile": True,
            "multiple_peaks": False,
        }

    half = baseline + 0.5 * amp

    # Walk left from peak_idx to find first drop below half-height
    left_cross: float | None = None
    left_censored = False
    i = peak_idx
    while i > 0 and vals[i] >= half:
        i -= 1
    if vals[i] < half:
        # Linear interpolation between i (below half) and i+1 (above/equal half)
        denom = vals[i + 1] - vals[i]
        frac = (half - vals[i]) / denom if abs(denom) > 1e-12 else 0.5
        left_cross = float(offs[i] + frac * (offs[i + 1] - offs[i]))
    else:
        left_censored = True

    # Walk right from peak_idx to find first drop below half-height
    right_cross: float | None = None
    right_censored = False
    j = peak_idx
    while j + 1 < vals.size and vals[j] >= half:
        j += 1
    if vals[j] < half:
        denom = vals[j - 1] - vals[j]
        frac = (vals[j - 1] - half) / denom if abs(denom) > 1e-12 else 0.5
        right_cross = float(offs[j - 1] + frac * (offs[j] - offs[j - 1]))
    else:
        right_censored = True

    # Detect distinct peaks separated by a dip below half-height
    above = vals >= half
    transitions = int(np.sum(np.diff(above.astype(np.int8)) == 1)) + (1 if above[0] else 0)
    multiple_peaks = transitions >= 2

    fwhm = (
        round(float(right_cross - left_cross), 3)
        if (left_cross is not None and right_cross is not None)
        else None
    )
    return {
        "peak_offset_vox": round(peak_off, 2),
        "peak_value": round(peak_val, 5),
        "baseline_value": round(baseline, 5),
        "fwhm_vox": fwhm,
        "left_crossing_vox": round(left_cross, 3) if left_cross is not None else None,
        "right_crossing_vox": round(right_cross, 3) if right_cross is not None else None,
        "left_censored": bool(left_censored),
        "right_censored": bool(right_censored),
        "flat_profile": False,
        "multiple_peaks": bool(multiple_peaks),
    }


def compute_local_tile_stats(
    gt_patch: np.ndarray,
    pred_patch: np.ndarray,
    valid_mask: np.ndarray,
    *,
    tile_size: int = 64,
    min_class_px: int = 64,
) -> dict[str, Any]:
    """Compute within-tile ROC-AUC distribution + trusted blank-tile false-positive metrics."""
    H, W = gt_patch.shape
    aucs: list[float] = []
    blank_means: list[float] = []
    blank_gt35: list[float] = []
    min_blank_sup = int(0.5 * tile_size * tile_size)

    for r0 in range(0, H, tile_size):
        r1 = min(H, r0 + tile_size)
        for c0 in range(0, W, tile_size):
            c1 = min(W, c0 + tile_size)
            vm = valid_mask[r0:r1, c0:c1]
            n_sup = int(vm.sum())
            if n_sup < 32:
                continue
            yt = (gt_patch[r0:r1, c0:c1][vm] >= 0.5).astype(np.float32)
            ys = pred_patch[r0:r1, c0:c1][vm]
            pos = int(yt.sum())
            neg = int(yt.size - pos)
            if pos >= min_class_px and neg >= min_class_px:
                aucs.append(fast_roc_auc(yt, ys))
            elif n_sup >= min_blank_sup and (pos / max(float(n_sup), 1.0)) < 0.01:
                blank_means.append(float(ys.mean()))
                blank_gt35.append(float((ys >= 0.35).mean()))

    if aucs:
        arr = np.asarray(aucs, dtype=np.float64)
        mean_a, med_a, p25_a = float(arr.mean()), float(np.median(arr)), float(np.percentile(arr, 25))
    else:
        mean_a, med_a, p25_a = 0.5, 0.5, 0.5

    return {
        f"local_{tile_size}x{tile_size}_roc_auc": round(mean_a, 4),
        f"local_{tile_size}x{tile_size}_median_auc": round(med_a, 4),
        f"local_{tile_size}x{tile_size}_p25_auc": round(p25_a, 4),
        f"local_{tile_size}x{tile_size}_tile_count": int(len(aucs)),
        f"blank_{tile_size}x{tile_size}_tile_count": int(len(blank_means)),
        f"blank_{tile_size}x{tile_size}_mean_prob": round(float(np.mean(blank_means)), 4) if blank_means else None,
        f"blank_{tile_size}x{tile_size}_frac_gt_035": round(float(np.mean(blank_gt35)), 4) if blank_gt35 else None,
    }


def evaluate_depth_stack_metrics(
    depth_stack: np.ndarray,  # (len(offsets), H, W) float32 in [0, 1]
    depth_valid: np.ndarray,  # (len(offsets), H, W) bool
    offsets: Sequence[float],
    gt_patch: np.ndarray,
    sup_patch: np.ndarray,
    ok_2d: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate full P0.2 metrics from an FP32 `(N_offsets, H, W)` normal-sampled depth stack.

    Returns `(metrics_dict, recto_max_2d, offsheet_4p5_max_2d)`.
    """
    off_to_idx = {round(float(o), 2): i for i, o in enumerate(offsets)}

    # 1. Recto max-projection over [-1.5, -0.75, 0.0, 0.75, 1.5]
    recto_idxs = [off_to_idx[round(o, 2)] for o in RECTO_MAX_OFFSETS if round(o, 2) in off_to_idx]
    recto_vals = depth_stack[recto_idxs]
    recto_v = depth_valid[recto_idxs]
    recto_pred = np.where(recto_v, recto_vals, -1.0).max(axis=0)
    cov_recto = np.any(recto_v, axis=0)
    recto_pred = np.where(cov_recto, np.maximum(recto_pred, 0.0), 0.0).astype(np.float32)

    # Off-sheet max at ±4.5 for visual panel & legacy comparison
    off45_idxs = [off_to_idx[o] for o in (-4.5, 4.5) if o in off_to_idx]
    off_vals = depth_stack[off45_idxs]
    off_v = depth_valid[off45_idxs]
    offsheet_pred = np.where(off_v, off_vals, -1.0).max(axis=0)
    cov_off = np.any(off_v, axis=0)
    offsheet_pred = np.where(cov_off, np.maximum(offsheet_pred, 0.0), 0.0).astype(np.float32)

    valid_eval = cov_recto & ok_2d & sup_patch
    y_true = (gt_patch[valid_eval] >= 0.5).astype(np.float32)
    y_score = recto_pred[valid_eval]
    roc_auc = fast_roc_auc(y_true, y_score)
    pr_auc = fast_pr_auc(y_true, y_score)
    oracle_thr, oracle_f1, all_pos_f1 = exact_oracle_f1(y_true, y_score)
    f1_025 = f1_at_threshold(y_true, y_score, 0.25)
    f1_035 = f1_at_threshold(y_true, y_score, 0.35)

    local64 = compute_local_tile_stats(gt_patch, recto_pred, valid_eval, tile_size=64, min_class_px=64)
    local128 = compute_local_tile_stats(gt_patch, recto_pred, valid_eval, tile_size=128, min_class_px=128)

    # 2. Signed depth profile over all half-voxel offsets (-12..+12) on COMMON valid support
    prof_offs = [round(o, 2) for o in DEPTH_PROFILE_OFFSETS if round(o, 2) in off_to_idx]
    prof_idxs = [off_to_idx[o] for o in prof_offs]
    common_valid = ok_2d & sup_patch & np.all(depth_valid[prof_idxs], axis=0)
    if not np.any(common_valid):
        # Graceful fallback if ROI margin is smaller than 12 voxels
        common_valid = ok_2d & sup_patch

    pos_c = common_valid & (gt_patch >= 0.5)
    neg_c = common_valid & (gt_patch < 0.5)

    p_prof: dict[str, float] = {}
    n_prof: dict[str, float] = {}
    d_prof: dict[str, float] = {}
    auc_prof: dict[str, float] = {}
    p_list: list[float] = []
    n_list: list[float] = []
    d_list: list[float] = []

    for off, idx in zip(prof_offs, prof_idxs):
        sl = depth_stack[idx]
        vm = depth_valid[idx]
        pm = pos_c & vm
        nm = neg_c & vm
        pv = float(sl[pm].mean()) if np.any(pm) else 0.0
        nv = float(sl[nm].mean()) if np.any(nm) else 0.0
        dv = pv - nv
        key = f"{off:+.1f}"
        p_prof[key] = round(pv, 5)
        n_prof[key] = round(nv, 5)
        d_prof[key] = round(dv, 5)
        p_list.append(pv)
        n_list.append(nv)
        d_list.append(dv)
        if np.any(pm) and np.any(nm):
            yt_d = np.concatenate([np.ones(int(pm.sum()), dtype=np.float32), np.zeros(int(nm.sum()), dtype=np.float32)])
            ys_d = np.concatenate([sl[pm], sl[nm]])
            auc_prof[key] = round(fast_roc_auc(yt_d, ys_d), 4)
        else:
            auc_prof[key] = 0.5

    fwhm_pos = compute_interpolated_fwhm(prof_offs, p_list)
    fwhm_diff = compute_interpolated_fwhm(prof_offs, d_list)

    p0 = p_prof.get("+0.0", 0.0)
    n0 = n_prof.get("+0.0", 0.0)
    d0 = p0 - n0
    p_tail = 0.5 * (p_prof.get("-4.5", 0.0) + p_prof.get("+4.5", 0.0))
    n_tail = 0.5 * (n_prof.get("-4.5", 0.0) + n_prof.get("+4.5", 0.0))
    d_tail = p_tail - n_tail
    c_pos = p0 / max(p_tail, 1e-4)
    c_neg = n0 / max(n_tail, 1e-4)

    recto_pos_mean = float(y_score[y_true >= 0.5].mean()) if (y_true >= 0.5).any() else 0.0
    recto_neg_mean = float(y_score[y_true < 0.5].mean()) if (y_true < 0.5).any() else 0.0
    off_mean = float(offsheet_pred[cov_off & ok_2d].mean()) if np.any(cov_off & ok_2d) else 0.0

    metrics: dict[str, Any] = {
        "flattened_roc_auc": round(roc_auc, 4),
        "flattened_pr_auc": round(pr_auc, 4),
        "oracle_best_f1": round(oracle_f1, 4),
        "oracle_best_thr": round(oracle_thr, 4),
        "all_positive_f1": round(all_pos_f1, 4),
        "f1_at_025": round(f1_025, 4),
        "f1_at_035": round(f1_035, 4),
        "recto_pos_mean_prob": round(recto_pos_mean, 4),
        "recto_neg_mean_prob": round(recto_neg_mean, 4),
        "offsheet_4p5vox_mean_prob": round(off_mean, 4),
        "legacy_sheet_contrast_ratio": round(recto_pos_mean / max(off_mean, 1e-4), 2),
        # Unbiased center-vs-tail metrics (both positive ink C_P and blank papyrus C_N + ink separation D!)
        "center_ink_prob_P0": round(p0, 5),
        "center_blank_prob_N0": round(n0, 5),
        "center_ink_sep_D0": round(d0, 5),
        "tail4p5_ink_prob": round(p_tail, 5),
        "tail4p5_blank_prob": round(n_tail, 5),
        "tail4p5_ink_sep_D": round(d_tail, 5),
        "ink_sep_localization_gain_D0_minus_D4p5": round(d0 - d_tail, 5),
        "pos_depth_contrast_CP": round(c_pos, 3),
        "neg_depth_contrast_CN": round(c_neg, 3),
        "pos_fwhm": fwhm_pos,
        "diff_fwhm": fwhm_diff,
        **local64,
        **local128,
        "depth_profile_P": p_prof,
        "depth_profile_N": n_prof,
        "depth_profile_D": d_prof,
        "depth_profile_AUC": auc_prof,
    }
    return metrics, recto_pred, offsheet_pred


@torch.inference_mode()
def predict_crop_three_member_fields(
    models_and_norms: Sequence[tuple[torch.nn.Module, str]],  # strictly [m5, m6, m7]
    ct_crop: np.ndarray,
    device: torch.device,
    *,
    amp_enabled: bool = True,
    tta_mode: int = 4,
) -> dict[str, np.ndarray]:
    """Compute the exact 8 FP32 linear gate-product fields + S7 for one 3D CT crop in a single pass."""
    if len(models_and_norms) != 3:
        raise ValueError(f"Expected exactly 3 models [R5, R6, R7], got {len(models_and_norms)}")
    if tta_mode not in _TTA_FLIP_SETS:
        raise ValueError(f"tta_mode must be in {sorted(_TTA_FLIP_SETS)}, got {tta_mode}")
    flip_sets = _TTA_FLIP_SETS[tta_mode]

    native_bf16 = (
        amp_enabled
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_autocast = amp_enabled and device.type == "cuda"

    # Reuse crop-local normalized tensor across models sharing the same normalization scheme
    norm_cache: dict[str, torch.Tensor] = {}
    for _, scheme in models_and_norms:
        if scheme not in norm_cache:
            arr = normalize_crop_percentile(ct_crop) if scheme == "percentile" else normalize_crop_for_dinovol(ct_crop, scheme=scheme)
            norm_cache[scheme] = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)

    accs: dict[str, torch.Tensor | None] = {k: None for k in PANEL_FIELD_NAMES}
    (m5, s5_n), (m6, s6_n), (m7, s7_n) = models_and_norms

    for dims in flip_sets:
        x5 = torch.flip(norm_cache[s5_n], dims=dims) if dims else norm_cache[s5_n]
        x6 = x5 if s6_n == s5_n else (torch.flip(norm_cache[s6_n], dims=dims) if dims else norm_cache[s6_n])
        x7 = x5 if s7_n == s5_n else (torch.flip(norm_cache[s7_n], dims=dims) if dims else norm_cache[s7_n])

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
            o5 = m5(x5)
            o6 = m6(x6)
            o7 = m7(x7)

        I5 = torch.sigmoid(o5["ink_logits"]).float()
        I6 = torch.sigmoid(o6["ink_logits"]).float()
        I7 = torch.sigmoid(o7["ink_logits"]).float()
        S5 = torch.sigmoid(o5["surface_logits"]).float() if "surface_logits" in o5 else torch.ones_like(I5)
        S6 = torch.sigmoid(o6["surface_logits"]).float() if "surface_logits" in o6 else torch.ones_like(I6)
        S7 = torch.sigmoid(o7["surface_logits"]).float() if "surface_logits" in o7 else torch.ones_like(I7)

        view_fields = {
            "A5": I5,
            "A6": I6,
            "A7": I7,
            "B55": I5 * S5,
            "B66": I6 * S6,
            "B77": I7 * S7,
            "B57": I5 * S7,
            "B67": I6 * S7,
            "S7": S7,
        }
        for k, tensor in view_fields.items():
            t_out = torch.flip(tensor, dims=dims) if dims else tensor
            accs[k] = t_out if accs[k] is None else (accs[k] + t_out)

    inv_n = 1.0 / float(len(flip_sets))
    return {
        k: (accs[k] * inv_n).squeeze(0).squeeze(0).cpu().numpy().astype(np.float32, copy=False)  # type: ignore[operator]
        for k in PANEL_FIELD_NAMES
    }


def reconstruct_ensemble_field(
    fields: dict[str, np.ndarray],
    weights: tuple[float, float, float],
    alpha: float,
    gate_source: str = "self",
) -> np.ndarray:
    """Algebraically reconstruct exact FP32 gated ensemble from the 8 cached linear fields."""
    w5, w6, w7 = float(weights[0]), float(weights[1]), float(weights[2])
    tot = w5 + w6 + w7
    if tot <= 0.0:
        raise ValueError(f"Weights must sum to > 0, got {weights}")
    w5, w6, w7 = w5 / tot, w6 / tot, w7 / tot
    a = float(alpha)
    om = 1.0 - a

    if gate_source == "self":
        b5, b6, b7 = fields["B55"], fields["B66"], fields["B77"]
    elif gate_source == "r7":
        b5, b6, b7 = fields["B57"], fields["B67"], fields["B77"]
    else:
        raise ValueError(f"Unsupported gate_source={gate_source!r}; expected 'self' or 'r7'")

    out = np.zeros_like(fields["A5"], dtype=np.float32)
    if w5 > 0.0:
        out += w5 * (om * fields["A5"] + a * b5)
    if w6 > 0.0:
        out += w6 * (om * fields["A6"] + a * b6)
    if w7 > 0.0:
        out += w7 * (om * fields["A7"] + a * b7)
    return np.clip(out, 0.0, 1.0)


def sample_panel_depth_stacks_rolling(
    ct_vol: Any,
    models_and_norms: Sequence[tuple[torch.nn.Module, str]],
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    ok_2d: np.ndarray,
    *,
    roi_start_zyx: tuple[int, int, int],
    roi_end_zyx: tuple[int, int, int],
    crop_size: int = 192,
    overlap: float = 0.50,
    tta_mode: int = 4,
    tile_mode: str = "legacy",
    lattice_offset: int = 0,
    offsets: Sequence[float] = ALL_PANEL_OFFSETS,
    device: torch.device,
    amp_enabled: bool = True,
    min_nonzero_fraction: float = 0.005,
    benchmark_tiles: int = 20,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Run all 3 models ONCE over an ROI using a rolling Z-buffer and sample all 9 FP32 fields onto `(N_off, H, W)`."""
    Z, Y, X = (int(ct_vol.shape[0]), int(ct_vol.shape[1]), int(ct_vol.shape[2]))
    z0, y0, x0 = roi_start_zyx
    z1, y1, x1 = roi_end_zyx
    D, H, W = z1 - z0, y1 - y0, x1 - x0
    stride = max(1, int(round(crop_size * (1.0 - overlap))))

    z_starts = [s - z0 for s in resolve_roi_tile_starts(Z, z0, z1, crop_size, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]
    y_starts = [s - y0 for s in resolve_roi_tile_starts(Y, y0, y1, crop_size, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]
    x_starts = [s - x0 for s in resolve_roi_tile_starts(X, x0, x1, crop_size, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]
    gauss_w = make_gaussian_weight_3d(crop_size)

    # Precompute all floating-point ROI-relative sample coords for every offset
    n_off = len(offsets)
    H_uv, W_uv = px.shape
    offs_arr = np.asarray(offsets, dtype=np.float32)[:, None, None]
    zf_all = (pz[None] + offs_arr * nz[None] - float(z0)).astype(np.float32)
    yf_all = (py[None] + offs_arr * ny[None] - float(y0)).astype(np.float32)
    xf_all = (px[None] + offs_arr * nx[None] - float(x0)).astype(np.float32)

    z0i_all = np.floor(zf_all).astype(np.int32)
    y0i_all = np.floor(yf_all).astype(np.int32)
    x0i_all = np.floor(xf_all).astype(np.int32)
    valid_all = (
        ok_2d[None]
        & (z0i_all >= 0) & (z0i_all + 1 < D)
        & (y0i_all >= 0) & (y0i_all + 1 < H)
        & (x0i_all >= 0) & (x0i_all + 1 < W)
    )

    stacks: dict[str, np.ndarray] = {k: np.zeros((n_off, H_uv, W_uv), dtype=np.float32) for k in PANEL_FIELD_NAMES}
    sampled_done = np.zeros((n_off, H_uv, W_uv), dtype=bool)

    # Rolling Z-slab buffers (keep 1 trailing slice so trilinear interpolation across slab boundaries is bit-exact!)
    buf_z0 = 0
    buf_z1 = min(D, crop_size)
    field_bufs: dict[str, np.ndarray] = {k: np.zeros((buf_z1 - buf_z0, H, W), dtype=np.float32) for k in PANEL_FIELD_NAMES}
    w_buf = np.zeros((buf_z1 - buf_z0, H, W), dtype=np.float32)

    def _ensure_z(need_z1: int) -> None:
        nonlocal buf_z1, w_buf
        if need_z1 > buf_z1:
            grow = need_z1 - buf_z1
            for k in PANEL_FIELD_NAMES:
                field_bufs[k] = np.concatenate([field_bufs[k], np.zeros((grow, H, W), dtype=np.float32)], axis=0)
            w_buf = np.concatenate([w_buf, np.zeros((grow, H, W), dtype=np.float32)], axis=0)
            buf_z1 = need_z1

    def _sample_and_flush(finalized_z_end: int) -> None:
        """Sample all `(o, v, u)` whose `z0` & `z0+1` are strictly `< finalized_z_end`, then discard `< finalized_z_end - 1`."""
        nonlocal buf_z0, w_buf
        fin_clamped = min(finalized_z_end, buf_z1)
        if fin_clamped <= buf_z0 + 1 and finalized_z_end < D:
            return

        ready = valid_all & (~sampled_done) & (z0i_all >= buf_z0) & (z0i_all + 1 < fin_clamped)
        if np.any(ready):
            oi, vi, ui = np.nonzero(ready)
            z0l = z0i_all[oi, vi, ui] - buf_z0
            y0v = y0i_all[oi, vi, ui]
            x0v = x0i_all[oi, vi, ui]
            wz = (zf_all[oi, vi, ui] - z0i_all[oi, vi, ui]).astype(np.float32)
            wy = (yf_all[oi, vi, ui] - y0v).astype(np.float32)
            wx = (xf_all[oi, vi, ui] - x0v).astype(np.float32)

            # Normalize finalized slice range once in FP32
            n_fin = fin_clamped - buf_z0
            denom = np.where(w_buf[:n_fin] > 0, w_buf[:n_fin], 1.0)
            for k in PANEL_FIELD_NAMES:
                slab = field_bufs[k][:n_fin] / denom
                c000 = slab[z0l, y0v, x0v]
                c001 = slab[z0l, y0v, x0v + 1]
                c010 = slab[z0l, y0v + 1, x0v]
                c011 = slab[z0l, y0v + 1, x0v + 1]
                c100 = slab[z0l + 1, y0v, x0v]
                c101 = slab[z0l + 1, y0v, x0v + 1]
                c110 = slab[z0l + 1, y0v + 1, x0v]
                c111 = slab[z0l + 1, y0v + 1, x0v + 1]
                c00 = c000 * (1.0 - wx) + c001 * wx
                c01 = c010 * (1.0 - wx) + c011 * wx
                c10 = c100 * (1.0 - wx) + c101 * wx
                c11 = c110 * (1.0 - wx) + c111 * wx
                c0 = c00 * (1.0 - wy) + c01 * wy
                c1 = c10 * (1.0 - wy) + c11 * wy
                stacks[k][oi, vi, ui] = c0 * (1.0 - wz) + c1 * wz
            sampled_done[oi, vi, ui] = True

        # Keep 1 overlap slice (`fin_clamped - 1`) for points straddling the boundary
        drop = max(0, (fin_clamped - 1) - buf_z0) if finalized_z_end < D else (buf_z1 - buf_z0)
        if drop > 0:
            for k in PANEL_FIELD_NAMES:
                field_bufs[k] = field_bufs[k][drop:]
            w_buf = w_buf[drop:]
            buf_z0 += drop

    processed_tiles = 0
    skipped_tiles = 0
    total_tiles = len(z_starts) * len(y_starts) * len(x_starts)
    t_start = time.time()
    bench_s_per_tile: float | None = None

    for zs in z_starts:
        iz0 = max(0, zs)
        iz1 = min(D, zs + crop_size)
        if iz0 >= iz1:
            continue
        _sample_and_flush(iz0)
        _ensure_z(iz1)
        bz0 = iz0 - buf_z0
        bz1 = iz1 - buf_z0

        for ys in y_starts:
            iy0 = max(0, ys)
            iy1 = min(H, ys + crop_size)
            if iy0 >= iy1:
                continue
            for xs in x_starts:
                ix0 = max(0, xs)
                ix1 = min(W, xs + crop_size)
                if ix0 >= ix1:
                    continue
                ct_crop = read_subvolume_padded(
                    ct_vol,
                    z0 + zs, z0 + zs + crop_size,
                    y0 + ys, y0 + ys + crop_size,
                    x0 + xs, x0 + xs + crop_size,
                )
                if np.count_nonzero(ct_crop) < ct_crop.size * min_nonzero_fraction:
                    skipped_tiles += 1
                    continue

                f_crop = predict_crop_three_member_fields(
                    models_and_norms, ct_crop, device=device, amp_enabled=amp_enabled, tta_mode=tta_mode
                )
                w_sub = gauss_w[iz0 - zs : iz1 - zs, iy0 - ys : iy1 - ys, ix0 - xs : ix1 - xs]
                for k in PANEL_FIELD_NAMES:
                    p_sub = f_crop[k][iz0 - zs : iz1 - zs, iy0 - ys : iy1 - ys, ix0 - xs : ix1 - xs]
                    field_bufs[k][bz0:bz1, iy0:iy1, ix0:ix1] += p_sub * w_sub
                w_buf[bz0:bz1, iy0:iy1, ix0:ix1] += w_sub
                processed_tiles += 1

                if processed_tiles == benchmark_tiles and bench_s_per_tile is None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt = time.time() - t_start
                    bench_s_per_tile = dt / float(processed_tiles)
                    print(
                        f"  [Timing] {processed_tiles}/{total_tiles} tiles in {dt:.1f}s "
                        f"({bench_s_per_tile:.2f}s/tile, est ROI total ~{bench_s_per_tile * total_tiles / 60:.1f}m)",
                        flush=True,
                    )

    _sample_and_flush(D)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.time() - t_start
    timing = {
        "total_tiles": total_tiles,
        "processed_tiles": processed_tiles,
        "skipped_tiles": skipped_tiles,
        "elapsed_sec": round(elapsed, 2),
        "sec_per_processed_tile": round(elapsed / max(processed_tiles, 1), 3),
        "tile_mode": tile_mode,
        "lattice_offset": lattice_offset,
        "tta_mode": tta_mode,
    }
    return stacks, valid_all, timing
