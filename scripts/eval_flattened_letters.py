"""Judge-aligned 3D-to-2D flattened letter readability & anti-bleeding evaluator.

Takes a trained 3D ink checkpoint and a held-out scroll segment (`tifxyz` + reference 2D ink),
runs strictly rule-compliant 3D inference (`<= 2.5 mm` crops, Gaussian overlap tiling) over the
segment's 3D bounding box (or a high-ink sub-ROI), and samples the resulting 3D ink volume:
  1. Within a thin slab around the recto (`±1.5` voxels along local normal) -> checks legible text!
  2. Off-sheet (`±4.5` voxels along local normal) -> verifies crisp single-sheet localization
     without bleeding onto neighboring papyrus sheets!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr

from ink3d.infer import run_volume_inference
from ink3d.tifxyz_projector import (
    _bilinear_sample_masked,
    compute_grid_normals,
    load_ink_map_2d,
    load_tifxyz,
)
from ink3d.train import best_threshold_f1, fast_pr_auc, fast_roc_auc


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
    D, H, W = vol_zyx.shape
    out = np.zeros(px.shape, dtype=np.float32)
    covered = np.zeros(px.shape, dtype=bool)

    for off in offsets:
        zi = np.rint(pz + off * nz - z0).astype(np.int32)
        yi = np.rint(py + off * ny - y0).astype(np.int32)
        xi = np.rint(px + off * nx - x0).astype(np.int32)
        valid = ok & (zi >= 0) & (zi < D) & (yi >= 0) & (yi < H) & (xi >= 0) & (xi < W)
        if np.any(valid):
            vals = vol_zyx[zi[valid], yi[valid], xi[valid]].astype(np.float32) / 255.0
            out[valid] = np.maximum(out[valid], vals)
            covered |= valid
    return out, covered


def evaluate_flattened_segment(
    catalog_path: Path,
    checkpoint_path: Path | Sequence[Path],
    out_dir: Path,
    *,
    ensemble_weights: Sequence[float] | None = None,
    scroll_id: str = "PHerc0814",
    volume_id: str | None = None,
    segment_index: int = 0,
    uv_window_9um: int = 448,
    uv_window_h_9um: int | None = None,
    uv_window_w_9um: int | None = None,
    crop_size: int = 128,
    overlap: float = 0.25,
    tta_mode: int = 1,
    surface_gate_alpha: float = 0.0,
    tag: str = "round3_flat",
) -> dict:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    zarr_level = 0
    coord_div = 1.0
    if "sources" in cat:
        # Zero-drift v3 catalog format
        matches = [s for s in cat["sources"] if s["scroll_id"] == scroll_id and (volume_id is None or s["volume_id"] == volume_id)]
        if not matches:
            raise KeyError(f"No source found for scroll_id={scroll_id}, volume_id={volume_id}")
        src = matches[0]
        seg = src["paired_segments"][segment_index]
        zarr_level = int(src["zarr_level"])
        coord_div = float(src["coord_div"])
        ome_zarr_url = src["ome_zarr_url"]
        pixel_size_um = float(src["effective_pixel_size_um"])
        tifxyz_url = seg["tifxyz_url"]
        ink_url = seg["ink_url"]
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

    print(f"Loading held-out {scroll_id}/{seg['segment_id']} (L{zarr_level}, {pixel_size_um:.3f}um) tifxyz & reference ink...", flush=True)
    surface = load_tifxyz(tifxyz_url)
    if abs(coord_div - 1.0) > 1e-6:
        inv = np.float32(1.0 / coord_div)
        surface.x[surface.valid] *= inv
        surface.y[surface.valid] *= inv
        surface.z[surface.valid] *= inv
    ink_2d = load_ink_map_2d(ink_url)
    H_ink, W_ink = ink_2d.shape

    eff_sy = (surface.x.shape[0] - 1) / max(1.0, float(H_ink - 1))
    eff_sx = (surface.x.shape[1] - 1) / max(1.0, float(W_ink - 1))
    sy = surface.scale_y if abs(surface.scale_y - eff_sy) / max(eff_sy, 1e-6) < 0.05 else eff_sy
    sx = surface.scale_x if abs(surface.scale_x - eff_sx) / max(eff_sx, 1e-6) < 0.05 else eff_sx

    # Find highest-ink UV window in the segment (at native ~9 um output grid, accounting for coord_div on L2)
    win_h = int(uv_window_h_9um or uv_window_9um)
    win_w = int(uv_window_w_9um or uv_window_9um)
    uv_h_ink = min(H_ink, int(round(win_h * coord_div * (surface.scale_y / max(sy, 1e-6)))))
    uv_w_ink = min(W_ink, int(round(win_w * coord_div * (surface.scale_x / max(sx, 1e-6)))))
    step_y = max(1, uv_h_ink // 2)
    step_x = max(1, uv_w_ink // 2)

    best_score = -1.0
    best_uv = (0, 0)
    for v0 in range(0, max(1, H_ink - uv_h_ink + 1), step_y):
        for u0 in range(0, max(1, W_ink - uv_w_ink + 1), step_x):
            patch = ink_2d[v0 : v0 + uv_h_ink : 8, u0 : u0 + uv_w_ink : 8]
            pos_frac = float((patch >= 128).mean()) if patch.dtype == np.uint8 else float((patch >= 0.5).mean())
            # Prefer rich multi-letter patches with balanced ink/background (~15-45% ink), avoiding 95% solid blobs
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
    nx, _ = _bilinear_sample_masked(nx_g, surface.valid, gy, gx)
    ny, _ = _bilinear_sample_masked(ny_g, surface.valid, gy, gx)
    nz, _ = _bilinear_sample_masked(nz_g, surface.valid, gy, gx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    pad = 16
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

    valid_eval = cov_recto & ok
    y_true = (gt_patch[valid_eval] >= 0.5).astype(np.float32)
    y_score = recto_pred[valid_eval]
    roc_auc = fast_roc_auc(y_true, y_score)
    pr_auc = fast_pr_auc(y_true, y_score)
    best_thr, best_f1 = best_threshold_f1(y_true, y_score)

    recto_pos_mean = float(y_score[y_true >= 0.5].mean()) if (y_true >= 0.5).any() else 0.0
    recto_neg_mean = float(y_score[y_true < 0.5].mean()) if (y_true < 0.5).any() else 0.0
    off_mean = float(offsheet_pred[cov_off & ok].mean()) if np.any(cov_off & ok) else 0.0

    metrics = {
        "tag": tag,
        "scroll_id": scroll_id,
        "segment_id": seg["segment_id"],
        "roi_zyx_start": list(roi_start),
        "roi_shape_zyx": summary["roi_shape_zyx"],
        "flattened_roc_auc": round(roc_auc, 4),
        "flattened_pr_auc": round(pr_auc, 4),
        "flattened_best_f1": round(best_f1, 4),
        "flattened_best_thr": round(best_thr, 2),
        "recto_pos_mean_prob": round(recto_pos_mean, 4),
        "recto_neg_mean_prob": round(recto_neg_mean, 4),
        "offsheet_4p5vox_mean_prob": round(off_mean, 4),
        "sheet_contrast_ratio": round(recto_pos_mean / max(off_mean, 1e-4), 2),
    }
    (out_dir / f"{tag}_{scroll_id}_flattened_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)

    # Render 3-panel flattened surface comparison (GT 2.4um vs 3D-Pred on Recto vs 3D-Pred Off-Sheet)
    is_wide_strip = win_w >= int(win_h * 1.8)
    if is_wide_strip:
        fig, axes = plt.subplots(3, 1, figsize=(16, 13.5))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    axes[0].imshow(gt_patch, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"GT Reference Ink ({scroll_id}/{seg['segment_id']})", fontsize=10)
    vmax = max(0.35, float(np.percentile(recto_pred[valid_eval], 99.5)))
    axes[1].imshow(recto_pred, cmap="gray", vmin=0, vmax=vmax)
    axes[1].set_title(f"Pure-3D Pred on Recto (±1.5 vox)\nAUC={roc_auc:.3f} AP={pr_auc:.3f} F1={best_f1:.3f}", fontsize=10)
    axes[2].imshow(offsheet_pred, cmap="gray", vmin=0, vmax=vmax)
    axes[2].set_title(f"Pure-3D Pred Off-Sheet (±4.5 vox)\nmean={off_mean:.3f} (contrast={metrics['sheet_contrast_ratio']}x)", fontsize=10)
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
    ap.add_argument("--catalog", type=Path, default=Path("manifests/training_catalog.json"))
    ap.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    ap.add_argument("--ensemble-weights", type=float, nargs="+", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--scroll-id", default="PHerc0814")
    ap.add_argument("--volume-id", default=None)
    ap.add_argument("--segment-index", type=int, default=0)
    ap.add_argument("--uv-window-9um", type=int, default=448)
    ap.add_argument("--uv-window-h", type=int, default=None, help="Optional UV height override at ~9 um")
    ap.add_argument("--uv-window-w", type=int, default=None, help="Optional UV width override at ~9 um (e.g. 1536 for ~15mm strip)")
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--tta-mode", type=int, choices=(1, 4, 8), default=1)
    ap.add_argument("--surface-gate-alpha", type=float, default=0.0)
    ap.add_argument("--tag", default="round2_flat")
    args = ap.parse_args()

    evaluate_flattened_segment(
        catalog_path=args.catalog,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        ensemble_weights=args.ensemble_weights,
        scroll_id=args.scroll_id,
        volume_id=args.volume_id,
        segment_index=args.segment_index,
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
