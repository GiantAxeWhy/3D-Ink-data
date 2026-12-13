"""Judge-aligned 3D-to-2D flattened letter readability, local stroke AUC & depth-profile evaluator.

Takes a trained 3D ink checkpoint (or fixed-weight ensemble) and a held-out scroll segment
(`tifxyz` + reference 2D curated `inklabels.zarr`/`supervision.zarr` or dual-reader consensus),
runs strictly rule-compliant 3D inference (`<= 2.5 mm` crops, Gaussian overlap tiling) over the
segment's 3D bounding box, and evaluates:
  1. Global & local `64x64`-tile stroke-vs-background ROC-AUC / exact AP / F1 strictly on
     supervised recto pixels (`supervision.zarr > 0` for curated human-marked labels!).
  2. Signed trilinear normal depth profile (`-6.0 .. +6.0` vox, step `0.5` vox) measuring peak
     offset (`peak_offset_vox`), sheet thickness (`fwhm_vox`), and **unbiased** same-position
     recto(`0.0`)-vs-offsheet(`±4.5`) single-slice contrast (exact `1.0x` on random noise).
  3. 3-panel high-res visual readability PNG comparing GT vs Pure-3D Recto vs Pure-3D Off-Sheet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import zarr

from ink3d.infer import run_volume_inference
from ink3d.panel_inference import (
    ALL_PANEL_OFFSETS,
    compute_interpolated_fwhm,
    compute_local_tile_stats,
    exact_oracle_f1,
    f1_at_threshold,
)
from ink3d.tifxyz_projector import (
    UVGridMapping,
    _bilinear_sample_masked,
    compute_grid_normals,
    load_curated_ink_label_2d,
    load_dual_reader_consensus_2d,
    load_ink_map_2d,
    load_tifxyz,
)
from ink3d.train import best_threshold_f1, fast_pr_auc, fast_roc_auc


def trilinear_sample_volume(
    vol_zyx: np.ndarray,
    zf: np.ndarray,
    yf: np.ndarray,
    xf: np.ndarray,
    ok: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Trilinearly interpolate `vol_zyx` (`uint8` scaled to `[0, 1]`) at floating `(zf, yf, xf)`."""
    D, H, W = vol_zyx.shape
    z0 = np.floor(zf).astype(np.int32)
    y0 = np.floor(yf).astype(np.int32)
    x0 = np.floor(xf).astype(np.int32)
    valid = ok & (z0 >= 0) & (z0 + 1 < D) & (y0 >= 0) & (y0 + 1 < H) & (x0 >= 0) & (x0 + 1 < W)

    out = np.zeros(zf.shape, dtype=np.float32)
    if not np.any(valid):
        return out, valid

    z0v, y0v, x0v = z0[valid], y0[valid], x0[valid]
    wz = (zf[valid] - z0v).astype(np.float32)
    wy = (yf[valid] - y0v).astype(np.float32)
    wx = (xf[valid] - x0v).astype(np.float32)

    c000 = vol_zyx[z0v, y0v, x0v].astype(np.float32)
    c001 = vol_zyx[z0v, y0v, x0v + 1].astype(np.float32)
    c010 = vol_zyx[z0v, y0v + 1, x0v].astype(np.float32)
    c011 = vol_zyx[z0v, y0v + 1, x0v + 1].astype(np.float32)
    c100 = vol_zyx[z0v + 1, y0v, x0v].astype(np.float32)
    c101 = vol_zyx[z0v + 1, y0v, x0v + 1].astype(np.float32)
    c110 = vol_zyx[z0v + 1, y0v + 1, x0v].astype(np.float32)
    c111 = vol_zyx[z0v + 1, y0v + 1, x0v + 1].astype(np.float32)

    c00 = c000 * (1.0 - wx) + c001 * wx
    c01 = c010 * (1.0 - wx) + c011 * wx
    c10 = c100 * (1.0 - wx) + c101 * wx
    c11 = c110 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c01 * wy
    c1 = c10 * (1.0 - wy) + c11 * wy
    val = (c0 * (1.0 - wz) + c1 * wz) / 255.0
    out[valid] = val
    return out, valid


def sample_3d_volume_on_surface(
    vol_zyx: np.ndarray,
    roi_start_zyx: tuple[int, int, int],
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    ok: np.ndarray,
    offsets: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Max-project a 3D volume over `offsets` along local surface normal onto the 2D UV patch."""
    z0, y0, x0 = roi_start_zyx
    out = np.zeros(px.shape, dtype=np.float32)
    covered = np.zeros(px.shape, dtype=bool)

    for off in offsets:
        vals, valid = trilinear_sample_volume(
            vol_zyx,
            pz + off * nz - z0,
            py + off * ny - y0,
            px + off * nx - x0,
            ok,
        )
        if np.any(valid):
            out[valid] = np.maximum(out[valid], vals[valid])
            covered |= valid
    return out, covered


def compute_normal_depth_profile(
    vol_zyx: np.ndarray,
    roi_start_zyx: tuple[int, int, int],
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    ok: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    offsets: list[float] | None = None,
) -> dict[str, Any]:
    """Measure unbiased ±12-vox signed normal depth profile with interpolated censoring-aware FWHM."""
    if offsets is None:
        offsets = [round(-12.0 + 0.5 * k, 2) for k in range(49)]  # -12.0 .. +12.0 step 0.5

    z0, y0, x0 = roi_start_zyx
    sampled_vals: list[np.ndarray] = []
    sampled_valid: list[np.ndarray] = []
    for off in offsets:
        vals, valid = trilinear_sample_volume(
            vol_zyx,
            pz + off * nz - z0,
            py + off * ny - y0,
            px + off * nx - x0,
            ok,
        )
        sampled_vals.append(vals)
        sampled_valid.append(valid)

    # Use common valid UV support across all offsets when non-empty
    common_v = np.all(np.stack(sampled_valid, axis=0), axis=0)
    use_common = bool(np.any(common_v & pos_mask) and np.any(common_v & neg_mask))

    pos_prof: dict[str, float] = {}
    neg_prof: dict[str, float] = {}
    diff_prof: dict[str, float] = {}
    pos_vals: list[float] = []
    diff_vals: list[float] = []

    for off, vals, valid in zip(offsets, sampled_vals, sampled_valid):
        vm = (common_v & valid) if use_common else valid
        pm = vm & pos_mask
        nm = vm & neg_mask
        p_mean = float(vals[pm].mean()) if np.any(pm) else 0.0
        n_mean = float(vals[nm].mean()) if np.any(nm) else 0.0
        d_mean = p_mean - n_mean
        key = f"{off:+.1f}"
        pos_prof[key] = round(p_mean, 5)
        neg_prof[key] = round(n_mean, 5)
        diff_prof[key] = round(d_mean, 5)
        pos_vals.append(p_mean)
        diff_vals.append(d_mean)

    fwhm_pos = compute_interpolated_fwhm(offsets, pos_vals)
    fwhm_diff = compute_interpolated_fwhm(offsets, diff_vals)

    d0 = pos_prof.get("+0.0", pos_prof.get("0.0", fwhm_pos["peak_value"]))
    n0 = neg_prof.get("+0.0", neg_prof.get("0.0", 0.0))
    off45_pos = 0.5 * (pos_prof.get("-4.5", 0.0) + pos_prof.get("+4.5", 0.0))
    off45_neg = 0.5 * (neg_prof.get("-4.5", 0.0) + neg_prof.get("+4.5", 0.0))
    unbiased_contrast = d0 / max(off45_pos, 1e-4)
    neg_contrast = n0 / max(off45_neg, 1e-4)

    return {
        "depth_peak_offset_vox": fwhm_pos["peak_offset_vox"],
        "depth_peak_pos_prob": round(float(fwhm_pos["peak_value"]), 4),
        "depth_fwhm_vox": fwhm_pos["fwhm_vox"],
        "pos_fwhm": fwhm_pos,
        "diff_fwhm": fwhm_diff,
        "same_pos_d0_prob": round(d0, 4),
        "same_pos_off4p5_prob": round(off45_pos, 4),
        "center_blank_prob_N0": round(n0, 4),
        "unbiased_same_pos_contrast": round(unbiased_contrast, 2),
        "neg_depth_contrast_CN": round(neg_contrast, 2),
        "ink_sep_localization_gain_D0_minus_D4p5": round((d0 - n0) - (off45_pos - off45_neg), 5),
        "depth_profile_pos": pos_prof,
        "depth_profile_neg": neg_prof,
        "depth_profile_diff": diff_prof,
    }


def compute_local_tile_roc_auc(
    gt_patch: np.ndarray,
    pred_patch: np.ndarray,
    valid_mask: np.ndarray,
    *,
    tile_size: int = 64,
    min_class_px: int = 64,
) -> tuple[float, int]:
    """Compute mean within-tile ROC-AUC across `tile_size x tile_size` local UV tiles.

    Directly measures crisp local stroke-vs-inter-stroke contrast inside Greek letters rather
    than global macro-illumination or ink-density gradients.
    """
    H, W = gt_patch.shape
    aucs: list[float] = []
    for r0 in range(0, H, tile_size):
        r1 = min(H, r0 + tile_size)
        for c0 in range(0, W, tile_size):
            c1 = min(W, c0 + tile_size)
            vm = valid_mask[r0:r1, c0:c1]
            if int(vm.sum()) < 2 * min_class_px:
                continue
            yt = (gt_patch[r0:r1, c0:c1][vm] >= 0.5).astype(np.float32)
            pos = int(yt.sum())
            neg = int(yt.size - pos)
            if pos < min_class_px or neg < min_class_px:
                continue
            ys = pred_patch[r0:r1, c0:c1][vm]
            aucs.append(fast_roc_auc(yt, ys))
    if not aucs:
        return 0.5, 0
    return float(np.mean(aucs)), len(aucs)


def evaluate_flattened_segment(
    catalog_path: Path,
    checkpoint_path: Path | Sequence[Path],
    out_dir: Path,
    *,
    ensemble_weights: Sequence[float] | None = None,
    scroll_id: str = "PHerc0814",
    volume_id: str | None = None,
    segment_index: int = 0,
    segment_id: str | None = None,
    uv_window_9um: int = 448,
    uv_window_h_9um: int | None = None,
    uv_window_w_9um: int | None = None,
    crop_size: int = 128,
    overlap: float = 0.25,
    tta_mode: int = 1,
    surface_gate_alpha: float = 0.0,
    tag: str = "round7_flat",
) -> dict:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    zarr_level = 0
    coord_div = 1.0
    label_kind = "teacher_tif"
    supervision_url = None
    ink_url_secondary = None
    if "sources" in cat:
        matches = [
            s for s in cat["sources"]
            if s["scroll_id"] == scroll_id and (volume_id is None or s["volume_id"] == volume_id)
        ]
        if not matches:
            raise KeyError(f"No source found for scroll_id={scroll_id}, volume_id={volume_id}")
        src = matches[0]
        if segment_id is not None:
            seg = next(
                (g for g in src["paired_segments"] if g["segment_id"] == segment_id or g.get("long_id") == segment_id),
                None,
            )
            if seg is None:
                raise KeyError(f"Segment {segment_id} not found in {scroll_id}/{src['volume_id']}")
        else:
            seg = src["paired_segments"][segment_index]
        zarr_level = int(src["zarr_level"])
        coord_div = float(src["coord_div"])
        ome_zarr_url = src["ome_zarr_url"]
        pixel_size_um = float(src["effective_pixel_size_um"])
        tifxyz_url = seg["tifxyz_url"]
        ink_url = seg["ink_url"]
        label_kind = str(seg.get("label_kind", "teacher_tif"))
        supervision_url = seg.get("supervision_url")
        ink_url_secondary = seg.get("ink_url_secondary")
    else:
        sc = next(s for s in cat["scrolls"] if s["scroll_id"] == scroll_id)
        vols_by_id = {v["volume_id"]: v for v in sc["volumes"]}
        seg = sc["paired_segments"][segment_index]
        mapping = next(
            m for m in seg["tifxyz_mappings"] if 7.5 <= float(vols_by_id[m["target_volume_id"]]["pixel_size_um"]) <= 10.0
        )
        vinfo = vols_by_id[mapping["target_volume_id"]]
        ome_zarr_url = vinfo["ome_zarr_url"]
        pixel_size_um = float(vinfo["pixel_size_um"])
        tifxyz_url = mapping["tifxyz_url"]
        ink_url = seg["vetted_ink_maps"][0]["ink_url"]

    print(
        f"Loading held-out {scroll_id}/{seg['segment_id']} "
        f"(L{zarr_level}, {pixel_size_um:.3f}um, {label_kind}) tifxyz & reference ink...",
        flush=True,
    )
    surface = load_tifxyz(tifxyz_url)
    if abs(coord_div - 1.0) > 1e-6:
        inv = np.float32(1.0 / coord_div)
        surface.x[surface.valid] *= inv
        surface.y[surface.valid] *= inv
        surface.z[surface.valid] *= inv

    sup_2d: np.ndarray | None = None
    orig_h = orig_w = 0
    label_ds = 1
    if label_kind == "curated_zarr":
        ink_2d, sup_2d, cur_meta = load_curated_ink_label_2d(ink_url, supervision_url, return_meta=True)
        orig_h, orig_w, label_ds = int(cur_meta["orig_h"]), int(cur_meta["orig_w"]), int(cur_meta["downsample"])
    elif label_kind == "dual_reader_tif" and ink_url_secondary:
        ink_2d, sup_2d = load_dual_reader_consensus_2d(ink_url, ink_url_secondary)
        orig_h, orig_w = int(ink_2d.shape[0]), int(ink_2d.shape[1])
    else:
        ink_2d = load_ink_map_2d(ink_url)
        orig_h, orig_w = int(ink_2d.shape[0]), int(ink_2d.shape[1])

    H_ink, W_ink = ink_2d.shape
    mapping = UVGridMapping.from_surface_and_shape(surface, orig_h, orig_w, downsample=label_ds)
    sy, sx = mapping.eff_sy, mapping.eff_sx

    # Find highest-ink supervised UV window in the segment (at native ~9 um output grid)
    win_h = int(uv_window_h_9um or uv_window_9um)
    win_w = int(uv_window_w_9um or uv_window_9um)
    uv_h_ink = min(H_ink, max(32, int(round(win_h * coord_div * (surface.scale_y / max(sy, 1e-6))))))
    uv_w_ink = min(W_ink, max(32, int(round(win_w * coord_div * (surface.scale_x / max(sx, 1e-6))))))
    step_y = max(1, uv_h_ink // 4)
    step_x = max(1, uv_w_ink // 4)

    best_score = -1.0
    best_uv = (0, 0)
    for v0 in range(0, max(1, H_ink - uv_h_ink + 1), step_y):
        for u0 in range(0, max(1, W_ink - uv_w_ink + 1), step_x):
            patch = ink_2d[v0 : v0 + uv_h_ink : 8, u0 : u0 + uv_w_ink : 8]
            if sup_2d is not None:
                sp = sup_2d[v0 : v0 + uv_h_ink : 8, u0 : u0 + uv_w_ink : 8]
                sup_frac = float(sp.mean())
                if sup_frac < 0.15:
                    continue
                p_sub = patch[sp]
                pos_frac = float((p_sub >= 128).mean()) if p_sub.dtype == np.uint8 else float((p_sub >= 0.5).mean())
                balance = pos_frac * (1.0 - pos_frac) if pos_frac >= 0.03 else pos_frac * 0.1
                score = balance * (sup_frac ** 1.5)
            else:
                pos_frac = float((patch >= 128).mean()) if patch.dtype == np.uint8 else float((patch >= 0.5).mean())
                score = pos_frac * (1.0 - pos_frac) if pos_frac >= 0.04 else pos_frac * 0.1

            cy_g = int(np.clip(round((v0 + uv_h_ink / 2) * sy), 0, surface.x.shape[0] - 1))
            cx_g = int(np.clip(round((u0 + uv_w_ink / 2) * sx), 0, surface.x.shape[1] - 1))
            if surface.valid[cy_g, cx_g] and score > best_score:
                best_score = score
                best_uv = (v0, u0)

    v0, u0 = best_uv
    vs = np.linspace(v0, min(H_ink - 1, v0 + uv_h_ink - 1), win_h).astype(np.int32)
    us = np.linspace(u0, min(W_ink - 1, u0 + uv_w_ink - 1), win_w).astype(np.int32)
    vv, uu = np.meshgrid(vs, us, indexing="ij")

    gy = vv.astype(np.float32) * sy
    gx = uu.astype(np.float32) * sx
    px, ok_x = _bilinear_sample_masked(surface.x, surface.valid, gy, gx)
    py, ok_y = _bilinear_sample_masked(surface.y, surface.valid, gy, gx)
    pz, ok_z = _bilinear_sample_masked(surface.z, surface.valid, gy, gx)
    ok = ok_x & ok_y & ok_z
    assert np.any(ok), "Selected UV patch has no valid 3D coordinates"

    nx_g, ny_g, nz_g = compute_grid_normals(surface)
    valid_n = surface.valid & ((nx_g * nx_g + ny_g * ny_g + nz_g * nz_g) > 0.25)
    nx, ok_nx = _bilinear_sample_masked(nx_g, valid_n, gy, gx)
    ny, ok_ny = _bilinear_sample_masked(ny_g, valid_n, gy, gx)
    nz, ok_nz = _bilinear_sample_masked(nz_g, valid_n, gy, gx)
    nlen_raw = np.sqrt(nx * nx + ny * ny + nz * nz)
    ok = ok & ok_nx & ok_ny & ok_nz & (nlen_raw > 1e-4)
    nlen = np.where(ok, nlen_raw, 1.0)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    pad = 20
    z_min, z_max = int(np.floor(pz[ok].min())) - pad, int(np.ceil(pz[ok].max())) + pad
    y_min, y_max = int(np.floor(py[ok].min())) - pad, int(np.ceil(py[ok].max())) + pad
    x_min, x_max = int(np.floor(px[ok].min())) - pad, int(np.ceil(px[ok].max())) + pad

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_zarr = out_dir / f"{tag}_{scroll_id}_pred.zarr"
    print(f"Running 3D inference over ROI z=[{z_min},{z_max}) y=[{y_min},{y_max}) x=[{x_min},{x_max})...", flush=True)
    summary = run_volume_inference(
        input_zarr=ome_zarr_url,
        checkpoint_path=checkpoint_path,
        output_zarr=pred_zarr,
        ensemble_weights=ensemble_weights,
        pixel_size_um=pixel_size_um,
        level=zarr_level,
        crop_size=crop_size,
        overlap=overlap,
        z_range=(z_min, z_max),
        y_range=(y_min, y_max),
        x_range=(x_min, x_max),
        tta_mode=tta_mode,
        surface_gate_alpha=surface_gate_alpha,
    )

    pred_vol = zarr.open(str(pred_zarr / "0"), mode="r")[:]
    roi_start = tuple(int(v) for v in summary["roi_zyx_start"])

    recto_pred, cov_recto = sample_3d_volume_on_surface(
        pred_vol, roi_start, px, py, pz, nx, ny, nz, ok, offsets=[-1.5, -0.75, 0.0, 0.75, 1.5]
    )
    offsheet_pred, cov_off = sample_3d_volume_on_surface(
        pred_vol, roi_start, px, py, pz, nx, ny, nz, ok, offsets=[-4.5, 4.5]
    )

    gt_patch_raw = ink_2d[vv, uu]
    gt_patch = (gt_patch_raw.astype(np.float32) / 255.0) if gt_patch_raw.dtype == np.uint8 else gt_patch_raw.astype(np.float32)
    sup_patch = (sup_2d[vv, uu] > 0) if sup_2d is not None else np.ones_like(ok, dtype=bool)

    valid_eval = cov_recto & ok & sup_patch
    y_true = (gt_patch[valid_eval] >= 0.5).astype(np.float32)
    y_score = recto_pred[valid_eval]
    roc_auc = fast_roc_auc(y_true, y_score)
    pr_auc = fast_pr_auc(y_true, y_score)
    best_thr, best_f1, all_pos_f1 = exact_oracle_f1(y_true, y_score)
    f1_025 = f1_at_threshold(y_true, y_score, 0.25)
    f1_035 = f1_at_threshold(y_true, y_score, 0.35)
    local_auc, local_tiles = compute_local_tile_roc_auc(gt_patch, recto_pred, valid_eval, tile_size=64, min_class_px=64)

    pos_mask_2d = valid_eval & (gt_patch >= 0.5)
    neg_mask_2d = valid_eval & (gt_patch < 0.5)
    depth_stats = compute_normal_depth_profile(
        pred_vol, roi_start, px, py, pz, nx, ny, nz, ok, pos_mask_2d, neg_mask_2d
    )

    recto_pos_mean = float(y_score[y_true >= 0.5].mean()) if (y_true >= 0.5).any() else 0.0
    recto_neg_mean = float(y_score[y_true < 0.5].mean()) if (y_true < 0.5).any() else 0.0
    off_mean = float(offsheet_pred[cov_off & ok].mean()) if np.any(cov_off & ok) else 0.0

    metrics = {
        "tag": tag,
        "scroll_id": scroll_id,
        "volume_id": volume_id or (src["volume_id"] if "sources" in cat else ""),
        "segment_id": seg["segment_id"],
        "label_kind": label_kind,
        "zarr_level": zarr_level,
        "pixel_size_um": pixel_size_um,
        "supervised_frac": round(float(sup_patch[ok].mean()) if np.any(ok) else 0.0, 4),
        "positive_frac_in_sup": round(float(y_true.mean()) if y_true.size else 0.0, 4),
        "roi_zyx_start": list(roi_start),
        "roi_shape_zyx": summary["roi_shape_zyx"],
        "flattened_roc_auc": round(roc_auc, 4),
        "local_64x64_roc_auc": round(local_auc, 4),
        "local_64x64_tile_count": int(local_tiles),
        "flattened_pr_auc": round(pr_auc, 4),
        "flattened_best_f1": round(best_f1, 4),
        "flattened_best_thr": round(best_thr, 4),
        "all_positive_f1": round(all_pos_f1, 4),
        "f1_at_025": round(f1_025, 4),
        "f1_at_035": round(f1_035, 4),
        "window_uv": {"v0": int(v0), "u0": int(u0), "uv_h_ink": int(uv_h_ink), "uv_w_ink": int(uv_w_ink), "uv_mapping": mapping.to_dict()},
        "recto_pos_mean_prob": round(recto_pos_mean, 4),
        "recto_neg_mean_prob": round(recto_neg_mean, 4),
        "offsheet_4p5vox_mean_prob": round(off_mean, 4),
        "sheet_contrast_ratio": round(recto_pos_mean / max(off_mean, 1e-4), 2),
        **depth_stats,
    }
    (out_dir / f"{tag}_{scroll_id}_flattened_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if not k.startswith("depth_profile_")}, indent=2), flush=True)

    # Render 3-panel flattened surface comparison (GT vs Pure-3D Recto vs Pure-3D Off-Sheet)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    is_wide_strip = win_w >= int(win_h * 1.8)
    if is_wide_strip:
        fig, axes = plt.subplots(3, 1, figsize=(16, 13.5))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.0))

    gt_vis = gt_patch.copy()
    if sup_2d is not None:
        # Tint unsupervised area dark-gray 0.15 so supervised human-marked region stands out cleanly
        gt_rgb = np.stack([gt_vis, gt_vis, gt_vis], axis=-1)
        gt_rgb[~sup_patch] = np.array([0.08, 0.12, 0.20], dtype=np.float32)
        axes[0].imshow(gt_rgb)
    else:
        axes[0].imshow(gt_vis, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(
        f"GT Reference ({scroll_id}/{seg['segment_id']} | L{zarr_level} {pixel_size_um:.2f}um | {label_kind})\n"
        f"sup={metrics['supervised_frac']*100:.1f}% pos={metrics['positive_frac_in_sup']*100:.1f}%",
        fontsize=9.5,
    )
    vmax = max(0.35, float(np.percentile(recto_pred[valid_eval], 99.5))) if np.any(valid_eval) else 0.5
    axes[1].imshow(recto_pred, cmap="gray", vmin=0, vmax=vmax)
    axes[1].set_title(
        f"Pure-3D Pred on Recto (±1.5 vox)\n"
        f"AUC={roc_auc:.3f} Local64={local_auc:.3f} AP={pr_auc:.3f} F1={best_f1:.3f}",
        fontsize=9.5,
    )
    axes[2].imshow(offsheet_pred, cmap="gray", vmin=0, vmax=vmax)
    fwhm_v = depth_stats["depth_fwhm_vox"]
    fwhm_txt = f"{fwhm_v:.1f}v" if fwhm_v is not None else "cens"
    axes[2].set_title(
        f"Pure-3D Pred Off-Sheet (±4.5 vox)\n"
        f"peak={depth_stats['depth_peak_offset_vox']:+.1f}v FWHM={fwhm_txt} "
        f"CP={depth_stats['unbiased_same_pos_contrast']}x CN={depth_stats['neg_depth_contrast_CN']}x",
        fontsize=9.5,
    )
    for ax in axes:
        ax.axis("off")
    plt.tight_layout(pad=1.5)
    png_path = out_dir / f"{tag}_{scroll_id}_flattened_letters.png"
    plt.savefig(png_path, dpi=180)
    plt.close(fig)
    print(f"Saved flattened readability PNG -> {png_path}", flush=True)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate 3D ink predictions sampled onto flattened held-out surface")
    ap.add_argument("--catalog", type=Path, default=Path("manifests/curated_native_v7_catalog.json"))
    ap.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    ap.add_argument("--ensemble-weights", type=float, nargs="+", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--scroll-id", default="PHerc0814")
    ap.add_argument("--volume-id", default=None)
    ap.add_argument("--segment-index", type=int, default=0)
    ap.add_argument("--segment-id", default=None, help="Optional explicit segment_id override (e.g. 20260115000000)")
    ap.add_argument("--uv-window-9um", type=int, default=448)
    ap.add_argument("--uv-window-h", type=int, default=None, help="Optional UV height override at ~9 um")
    ap.add_argument("--uv-window-w", type=int, default=None, help="Optional UV width override at ~9 um (e.g. 1536 for ~15mm strip)")
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--tta-mode", type=int, choices=(1, 4, 8), default=1)
    ap.add_argument("--surface-gate-alpha", type=float, default=0.0)
    ap.add_argument("--tag", default="round7_flat")
    args = ap.parse_args()

    evaluate_flattened_segment(
        catalog_path=args.catalog,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        ensemble_weights=args.ensemble_weights,
        scroll_id=args.scroll_id,
        volume_id=args.volume_id,
        segment_index=args.segment_index,
        segment_id=args.segment_id,
        uv_window_9um=args.uv_window_9um,
        uv_window_h_9um=args.uv_window_h,
        uv_window_w_9um=args.uv_window_w,
        crop_size=args.crop_size,
        overlap=args.overlap,
        tta_mode=args.tta_mode,
        surface_gate_alpha=args.surface_gate_alpha,
        tag=args.tag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
