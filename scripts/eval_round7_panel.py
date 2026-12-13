"""Single-pass 3-model Round 7 Panel Evaluator + PHerc0814 Stripe/Tiling/Branch Diagnostic (P0.1-P0.3).

Loads `(R5, R6, R7)` EMA checkpoints ONCE on GPU, runs ONE tiled pass per locked target using
rolling FP32 Z-slab trilinear sampling, caches the exact 8 algebraic gate-product fields
`(A5, A6, A7, B55, B66, B77, B57, B67, S7)`, and evaluates all 72 exact FP32 ensemble/gating
configurations (`9 weight vectors x 4 alphas x 2 gate sources [self, r7]`) across all 6 locked
targets — including `R5+R6 ink gated by R7 surface` and `10%/20%/40% R7 triples`!

Also runs the P0.3 PHerc0814 diagnostic comparing:
  - `legacy` vs `centered` Y-axis vs `global_lattice(0)` vs `global_lattice(37)` tiling
  - R7 `decoder_logits` vs `shortcut_logits` vs `surface_probs` branch decomposition + FFT stripe energy
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ink3d.compliance import validate_crop_physical_size
from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.infer import load_model_from_checkpoint, make_gaussian_weight_3d, resolve_roi_tile_starts
from ink3d.panel_inference import (
    ALL_PANEL_OFFSETS,
    DEFAULT_ABLATION_WEIGHTS,
    DEFAULT_ALPHAS,
    DEFAULT_GATE_SOURCES,
    evaluate_depth_stack_metrics,
    reconstruct_ensemble_field,
    sample_panel_depth_stacks_rolling,
    sha256_file_head,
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
from ink3d.zarr_io import normalize_crop_percentile, open_ome_zarr_array, read_subvolume_padded

# Locked 6-target Round 7 evaluation panel (identical scrolls/volumes/segments to Round 7.0!)
LOCKED_PANEL_TARGETS: list[tuple[str, str, str, str]] = [
    ("nat864_0009B",   "PHerc0009B", "20250521125136", "20250919125754"),
    ("nat936_0814",    "PHerc0814",  "20250804134230", "20250925161630"),
    ("blind864_0306B", "PHerc0306B", "20250521133212", "20261028110559"),
    ("curL2_0009B",    "PHerc0009B", "20250820154339", "20250919125754"),
    ("curL2_0814",     "PHerc0814",  "20260309142202", "20260226000000"),
    ("curNat936_w044", "PHerc0139",  "20250728140407", "20260115000000"),
]

# Key visual configurations rendered in fixed [0, 0.5] scale for apples-to-apples human inspection
HERO_VISUAL_CONFIGS: list[tuple[str, float, str]] = [
    ("r5_solo",         0.20, "self"),
    ("r6_solo",         0.20, "self"),
    ("r7_solo",         0.20, "self"),
    ("r5_r6_incumbent", 0.20, "self"),
    ("r5_r6_incumbent", 0.20, "r7"),
    ("r5_r6_incumbent", 0.50, "r7"),
    ("r7_r6_replace",   0.20, "self"),
    ("triple_r7_10",    0.20, "self"),
    ("triple_r7_10",    0.20, "r7"),
]


def _sync_file(src: Path, backup_dir: Path | None) -> None:
    if backup_dir is None or not src.exists():
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, backup_dir / src.name)
    except OSError as exc:
        print(f"[sync warning] {src.name}: {exc}", flush=True)


def prepare_target_geometry(
    cat: dict[str, Any],
    scroll_id: str,
    volume_id: str,
    segment_id: str,
    *,
    win_h: int = 512,
    win_w: int = 512,
    roi_pad: int = 20,
    locked_window: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Load surface + label + authoritative UVGridMapping + exact ROI bounds for one panel target."""
    src = next(s for s in cat["sources"] if s["scroll_id"] == scroll_id and s["volume_id"] == volume_id)
    seg = next(g for g in src["paired_segments"] if g["segment_id"] == segment_id or g.get("long_id") == segment_id)

    zarr_level = int(src["zarr_level"])
    coord_div = float(src["coord_div"])
    pixel_size_um = float(src["effective_pixel_size_um"])
    label_kind = str(seg.get("label_kind", "teacher_tif"))

    surface = load_tifxyz(seg["tifxyz_url"])
    if abs(coord_div - 1.0) > 1e-6:
        inv = np.float32(1.0 / coord_div)
        surface.x[surface.valid] *= inv
        surface.y[surface.valid] *= inv
        surface.z[surface.valid] *= inv

    sup_2d: np.ndarray | None = None
    orig_h = orig_w = 0
    ds = 1
    if label_kind == "curated_zarr":
        ink_2d, sup_2d, meta = load_curated_ink_label_2d(
            seg["ink_url"], seg.get("supervision_url"), return_meta=True
        )
        orig_h, orig_w, ds = int(meta["orig_h"]), int(meta["orig_w"]), int(meta["downsample"])
    elif label_kind == "dual_reader_tif" and seg.get("ink_url_secondary"):
        ink_2d, sup_2d = load_dual_reader_consensus_2d(seg["ink_url"], seg["ink_url_secondary"])
        orig_h, orig_w = int(ink_2d.shape[0]), int(ink_2d.shape[1])
    else:
        ink_2d = load_ink_map_2d(seg["ink_url"])
        orig_h, orig_w = int(ink_2d.shape[0]), int(ink_2d.shape[1])

    H_ink, W_ink = ink_2d.shape
    mapping = UVGridMapping.from_surface_and_shape(surface, orig_h, orig_w, downsample=ds)

    if locked_window is not None:
        v0 = int(locked_window["v0"])
        u0 = int(locked_window["u0"])
        uv_h_ink = int(locked_window["uv_h_ink"])
        uv_w_ink = int(locked_window["uv_w_ink"])
    else:
        uv_h_ink = min(H_ink, max(32, int(round(win_h * coord_div * (surface.scale_y / max(mapping.eff_sy, 1e-6))))))
        uv_w_ink = min(W_ink, max(32, int(round(win_w * coord_div * (surface.scale_x / max(mapping.eff_sx, 1e-6))))))
        step_y = max(1, uv_h_ink // 4)
        step_x = max(1, uv_w_ink // 4)
        best_score = -1.0
        best_uv = (0, 0)
        for v_c in range(0, max(1, H_ink - uv_h_ink + 1), step_y):
            for u_c in range(0, max(1, W_ink - uv_w_ink + 1), step_x):
                patch = ink_2d[v_c : v_c + uv_h_ink : 8, u_c : u_c + uv_w_ink : 8]
                if sup_2d is not None:
                    sp = sup_2d[v_c : v_c + uv_h_ink : 8, u_c : u_c + uv_w_ink : 8]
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
                gy_c, gx_c = mapping.uv_to_grid(np.array([v_c + uv_h_ink / 2.0]), np.array([u_c + uv_w_ink / 2.0]))
                cy_g = int(np.clip(round(float(gy_c[0])), 0, surface.x.shape[0] - 1))
                cx_g = int(np.clip(round(float(gx_c[0])), 0, surface.x.shape[1] - 1))
                if surface.valid[cy_g, cx_g] and score > best_score:
                    best_score = score
                    best_uv = (v_c, u_c)
        v0, u0 = best_uv

    vs = np.linspace(v0, min(H_ink - 1, v0 + uv_h_ink - 1), win_h).astype(np.int32)
    us = np.linspace(u0, min(W_ink - 1, u0 + uv_w_ink - 1), win_w).astype(np.int32)
    vv, uu = np.meshgrid(vs, us, indexing="ij")
    gy, gx = mapping.uv_to_grid(vv, uu)

    px, ok_x = _bilinear_sample_masked(surface.x, surface.valid, gy, gx)
    py, ok_y = _bilinear_sample_masked(surface.y, surface.valid, gy, gx)
    pz, ok_z = _bilinear_sample_masked(surface.z, surface.valid, gy, gx)
    ok = ok_x & ok_y & ok_z
    assert np.any(ok), f"No valid 3D coords in window for {scroll_id}/{segment_id}"

    nx_g, ny_g, nz_g = compute_grid_normals(surface)
    valid_n = surface.valid & ((nx_g * nx_g + ny_g * ny_g + nz_g * nz_g) > 0.25)
    nx, ok_nx = _bilinear_sample_masked(nx_g, valid_n, gy, gx)
    ny, ok_ny = _bilinear_sample_masked(ny_g, valid_n, gy, gx)
    nz, ok_nz = _bilinear_sample_masked(nz_g, valid_n, gy, gx)
    nlen_raw = np.sqrt(nx * nx + ny * ny + nz * nz)
    ok = ok & ok_nx & ok_ny & ok_nz & (nlen_raw > 1e-4)
    nlen = np.where(ok, nlen_raw, 1.0)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    gt_raw = ink_2d[vv, uu]
    gt_patch = (gt_raw.astype(np.float32) / 255.0) if gt_raw.dtype == np.uint8 else gt_raw.astype(np.float32)
    sup_patch = (sup_2d[vv, uu] > 0) if sup_2d is not None else np.ones_like(ok, dtype=bool)

    ct_vol = open_ome_zarr_array(src["ome_zarr_url"], level=zarr_level)
    Z, Y, X = (int(ct_vol.shape[0]), int(ct_vol.shape[1]), int(ct_vol.shape[2]))
    z_min = max(0, int(np.floor(pz[ok].min())) - roi_pad)
    z_max = min(Z, int(np.ceil(pz[ok].max())) + roi_pad)
    y_min = max(0, int(np.floor(py[ok].min())) - roi_pad)
    y_max = min(Y, int(np.ceil(py[ok].max())) + roi_pad)
    x_min = max(0, int(np.floor(px[ok].min())) - roi_pad)
    x_max = min(X, int(np.ceil(px[ok].max())) + roi_pad)

    return {
        "src": src,
        "seg": seg,
        "ct_vol": ct_vol,
        "px": px, "py": py, "pz": pz,
        "nx": nx, "ny": ny, "nz": nz,
        "ok": ok,
        "gt_patch": gt_patch,
        "sup_patch": sup_patch,
        "roi_start": (z_min, y_min, x_min),
        "roi_end": (z_max, y_max, x_max),
        "window_provenance": {
            "scroll_id": scroll_id,
            "volume_id": volume_id,
            "segment_id": segment_id,
            "label_kind": label_kind,
            "zarr_level": zarr_level,
            "pixel_size_um": pixel_size_um,
            "v0": int(v0), "u0": int(u0),
            "uv_h_ink": int(uv_h_ink), "uv_w_ink": int(uv_w_ink),
            "win_h": int(win_h), "win_w": int(win_w),
            "uv_mapping": mapping.to_dict(),
            "roi_zyx_start": [z_min, y_min, x_min],
            "roi_zyx_end": [z_max, y_max, x_max],
            "roi_shape_zyx": [z_max - z_min, y_max - y_min, x_max - x_min],
            "mesh_url": seg["tifxyz_url"],
            "label_url": seg["ink_url"],
            "supervision_url": seg.get("supervision_url"),
        },
    }


def render_fixed_scale_comparison(
    gt_patch: np.ndarray,
    sup_patch: np.ndarray,
    panels: list[tuple[str, np.ndarray, dict[str, Any]]],
    out_png: Path,
    title: str,
) -> None:
    """Render GT + key model configs on IDENTICAL fixed probability scale [0.0, 0.50] for honest comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = 1 + len(panels)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 5.2))
    gt_rgb = np.stack([gt_patch, gt_patch, gt_patch], axis=-1)
    gt_rgb[~sup_patch] = np.array([0.08, 0.12, 0.20], dtype=np.float32)
    axes[0].imshow(gt_rgb)
    axes[0].set_title("GT Reference\n(navy = unsupervised)", fontsize=9)
    axes[0].axis("off")

    for ax, (label, img, m) in zip(axes[1:], panels):
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=0.50)
        fwhm_s = m["pos_fwhm"]["fwhm_vox"]
        fwhm_str = f"{fwhm_s:.1f}v" if fwhm_s is not None else "cens"
        ax.set_title(
            f"{label}\nAUC={m['flattened_roc_auc']:.3f} L64={m['local_64x64_roc_auc']:.3f}\n"
            f"CP={m['pos_depth_contrast_CP']:.2f}x CN={m['neg_depth_contrast_CN']:.2f}x FWHM={fwhm_str}",
            fontsize=8.5,
        )
        ax.axis("off")

    fig.suptitle(f"{title}  [FIXED SCALE vmin=0.0, vmax=0.50]", fontsize=11)
    plt.tight_layout(pad=1.2)
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def run_0814_stripe_diagnostic(
    geom: dict[str, Any],
    r7_model: torch.nn.Module,
    r7_norm: str,
    device: torch.device,
    out_dir: Path,
    *,
    crop_size: int = 192,
    overlap: float = 0.50,
    tta_mode: int = 1,
) -> dict[str, Any]:
    """P0.3 Diagnostic on PHerc0814 L0: isolate tiling geometry vs decoder/shortcut/surface stripe source."""
    ct_vol = geom["ct_vol"]
    Z, Y, X = (int(ct_vol.shape[0]), int(ct_vol.shape[1]), int(ct_vol.shape[2]))
    z0, y0, x0 = geom["roi_start"]
    z1, y1, x1 = geom["roi_end"]
    D, H, W = z1 - z0, y1 - y0, x1 - x0
    stride = max(1, int(round(crop_size * (1.0 - overlap))))
    gauss_w = make_gaussian_weight_3d(crop_size)
    px, py, pz = geom["px"], geom["py"], geom["pz"]
    nx, ny, nz, ok = geom["nx"], geom["ny"], geom["nz"], geom["ok"]
    gt_patch, sup_patch = geom["gt_patch"], geom["sup_patch"]

    native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_autocast = device.type == "cuda"

    def _fft_stripe_energy(img_2d: np.ndarray) -> float:
        """Fraction of AC spatial-frequency power in the 18..40 px period band (where R7 stripes appeared)."""
        x = img_2d.astype(np.float64) - float(img_2d.mean())
        F2 = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2
        hh, ww = F2.shape
        fy = np.fft.fftshift(np.fft.fftfreq(hh))[:, None]
        fx = np.fft.fftshift(np.fft.fftfreq(ww))[None, :]
        fr = np.sqrt(fx * fx + fy * fy)
        ac = fr > (1.0 / 128.0)
        band = (fr >= (1.0 / 40.0)) & (fr <= (1.0 / 18.0))
        return float(F2[band].sum() / max(float(F2[ac].sum()), 1e-12))

    def _eval_mode(tile_mode: str, lattice_offset: int, collect_branches: bool = False) -> dict[str, Any]:
        z_starts = [s - z0 for s in resolve_roi_tile_starts(Z, z0, z1, crop_size, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]
        y_starts = [s - y0 for s in resolve_roi_tile_starts(Y, y0, y1, crop_size, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]
        x_starts = [s - x0 for s in resolve_roi_tile_starts(X, x0, x1, crop_size, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]
        keys = ("ink", "decoder", "shortcut", "surface") if collect_branches else ("ink",)
        bufs = {k: np.zeros((D, H, W), dtype=np.float32) for k in keys}
        wbuf = np.zeros((D, H, W), dtype=np.float32)

        for zs in z_starts:
            iz0, iz1 = max(0, zs), min(D, zs + crop_size)
            for ys in y_starts:
                iy0, iy1 = max(0, ys), min(H, ys + crop_size)
                for xs in x_starts:
                    ix0, ix1 = max(0, xs), min(W, xs + crop_size)
                    ct_c = read_subvolume_padded(ct_vol, z0 + zs, z0 + zs + crop_size, y0 + ys, y0 + ys + crop_size, x0 + xs, x0 + xs + crop_size)
                    if np.count_nonzero(ct_c) < ct_c.size * 0.005:
                        continue
                    arr = normalize_crop_percentile(ct_c) if r7_norm == "percentile" else normalize_crop_for_dinovol(ct_c, scheme=r7_norm)
                    xt = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                        out = r7_model(xt, return_diagnostics=collect_branches)
                    w_sub = gauss_w[iz0 - zs : iz1 - zs, iy0 - ys : iy1 - ys, ix0 - xs : ix1 - xs]
                    preds = {"ink": torch.sigmoid(out["ink_logits"]).float().squeeze().cpu().numpy()}
                    if collect_branches:
                        preds["decoder"] = torch.sigmoid(out["decoder_logits"]).float().squeeze().cpu().numpy() if "decoder_logits" in out else preds["ink"]
                        preds["shortcut"] = torch.sigmoid(out["shortcut_logits"]).float().squeeze().cpu().numpy() if "shortcut_logits" in out else np.zeros_like(preds["ink"])
                        preds["surface"] = torch.sigmoid(out["surface_logits"]).float().squeeze().cpu().numpy() if "surface_logits" in out else np.ones_like(preds["ink"])
                    for k in keys:
                        bufs[k][iz0:iz1, iy0:iy1, ix0:ix1] += preds[k][iz0 - zs : iz1 - zs, iy0 - ys : iy1 - ys, ix0 - xs : ix1 - xs] * w_sub
                    wbuf[iz0:iz1, iy0:iy1, ix0:ix1] += w_sub

        denom = np.where(wbuf > 0, wbuf, 1.0)
        res_entry: dict[str, Any] = {"tile_mode": tile_mode, "lattice_offset": lattice_offset, "y_starts_global": [y0 + s for s in y_starts]}
        # Sample at recto d=0.0 & compute Local64 + stripe FFT energy
        zi = np.clip(np.rint(pz - z0).astype(np.int32), 0, D - 1)
        yi = np.clip(np.rint(py - y0).astype(np.int32), 0, H - 1)
        xi = np.clip(np.rint(px - x0).astype(np.int32), 0, W - 1)
        valid_e = ok & sup_patch
        from ink3d.panel_inference import compute_local_tile_stats
        from ink3d.train import fast_roc_auc

        branch_imgs: dict[str, np.ndarray] = {}
        for k in keys:
            vol_k = bufs[k] / denom
            sl = np.where(ok, vol_k[zi, yi, xi], 0.0).astype(np.float32)
            branch_imgs[k] = sl
            yt = (gt_patch[valid_e] >= 0.5).astype(np.float32)
            ys_k = sl[valid_e]
            l64 = compute_local_tile_stats(gt_patch, sl, valid_e, tile_size=64, min_class_px=64)
            res_entry[k] = {
                "auc_d0": round(fast_roc_auc(yt, ys_k), 4),
                "local64_d0": l64["local_64x64_roc_auc"],
                "stripe_band_fft_frac": round(_fft_stripe_energy(sl), 4),
                "mean_prob": round(float(ys_k.mean()), 4),
            }
        if collect_branches:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
            for ax, k in zip(axes, keys):
                ax.imshow(branch_imgs[k], cmap="gray", vmin=0.0, vmax=0.60)
                st = res_entry[k]
                ax.set_title(f"R7 {k} (d=0)\nAUC={st['auc_d0']:.3f} L64={st['local64_d0']:.3f} FFT={st['stripe_band_fft_frac']:.3f}", fontsize=9)
                ax.axis("off")
            plt.tight_layout()
            plt.savefig(out_dir / "diag_0814_r7_branches.png", dpi=160)
            plt.close(fig)
        return res_entry

    diag = {
        "legacy_tiling": _eval_mode("legacy", 0, collect_branches=True),
        "centered_tiling": _eval_mode("centered", 0, collect_branches=False),
        "global_lattice_0": _eval_mode("global_lattice", 0, collect_branches=False),
        "global_lattice_37": _eval_mode("global_lattice", 37, collect_branches=False),
    }
    (out_dir / "diag_0814_stripe_and_tiling.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    print("PHerc0814 Diagnostic complete:", json.dumps(diag, indent=2), flush=True)
    return diag


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-pass 3-model Round 7 panel evaluator & diagnostic")
    ap.add_argument("--catalog", type=Path, default=Path("manifests/curated_native_v7_catalog.json"))
    ap.add_argument("--ckpt-r5", type=Path, required=True)
    ap.add_argument("--ckpt-r6", type=Path, required=True)
    ap.add_argument("--ckpt-r7", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/round7_panel"))
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive mirror dir")
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--overlap", type=float, default=0.50)
    ap.add_argument("--tta-mode", type=int, choices=(1, 4, 8), default=4)
    ap.add_argument("--tile-mode", choices=("legacy", "centered", "global_lattice"), default="centered")
    ap.add_argument("--targets", nargs="*", default=None, help="Optional subset of target short names")
    ap.add_argument("--skip-0814-diag", action="store_true")
    ap.add_argument("--save-field-cache", action="store_true", help="Save FP32 depth stacks as .npz for offline reuse")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cat = json.loads(args.catalog.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_hashes = {
        "r5": {"path": str(args.ckpt_r5), "sha256_head": sha256_file_head(str(args.ckpt_r5)), "bytes": os.path.getsize(args.ckpt_r5)},
        "r6": {"path": str(args.ckpt_r6), "sha256_head": sha256_file_head(str(args.ckpt_r6)), "bytes": os.path.getsize(args.ckpt_r6)},
        "r7": {"path": str(args.ckpt_r7), "sha256_head": sha256_file_head(str(args.ckpt_r7)), "bytes": os.path.getsize(args.ckpt_r7)},
    }
    print("Loading 3 EMA checkpoints ONCE onto", device, json.dumps(ckpt_hashes, indent=2), flush=True)
    m5, c5 = load_model_from_checkpoint(args.ckpt_r5, device=device, use_ema=True, crop_size_override=args.crop_size)
    m6, c6 = load_model_from_checkpoint(args.ckpt_r6, device=device, use_ema=True, crop_size_override=args.crop_size)
    m7, c7 = load_model_from_checkpoint(args.ckpt_r7, device=device, use_ema=True, crop_size_override=args.crop_size)
    models_and_norms = [
        (m5, str(c5.get("normalization_scheme", "robust"))),
        (m6, str(c6.get("normalization_scheme", "robust"))),
        (m7, str(c7.get("normalization_scheme", "robust"))),
    ]

    selected_targets = [
        t for t in LOCKED_PANEL_TARGETS if (not args.targets or t[0] in set(args.targets))
    ]
    all_target_results: dict[str, Any] = {}
    locked_windows_out: dict[str, Any] = {}
    t_global = time.time()

    for short_name, scroll_id, vol_id, seg_id in selected_targets:
        per_target_json = out_dir / f"panel_{short_name}.json"
        if per_target_json.exists():
            print(f"\n[resume] Loading cached target results from {per_target_json}", flush=True)
            all_target_results[short_name] = json.loads(per_target_json.read_text(encoding="utf-8"))
            locked_windows_out[short_name] = all_target_results[short_name]["window_provenance"]
            continue

        print(f"\n================ Single-Pass 3-Model Panel: {short_name} ({scroll_id}/{seg_id}) ================", flush=True)
        geom = prepare_target_geometry(cat, scroll_id, vol_id, seg_id, win_h=512, win_w=512, roi_pad=20)
        validate_crop_physical_size((args.crop_size, args.crop_size, args.crop_size), geom["window_provenance"]["pixel_size_um"])
        locked_windows_out[short_name] = geom["window_provenance"]

        stacks, valid_all, timing = sample_panel_depth_stacks_rolling(
            geom["ct_vol"],
            models_and_norms,
            geom["px"], geom["py"], geom["pz"],
            geom["nx"], geom["ny"], geom["nz"],
            geom["ok"],
            roi_start_zyx=geom["roi_start"],
            roi_end_zyx=geom["roi_end"],
            crop_size=args.crop_size,
            overlap=args.overlap,
            tta_mode=args.tta_mode,
            tile_mode=args.tile_mode,
            offsets=ALL_PANEL_OFFSETS,
            device=device,
        )
        print(f"  Completed 3-model forward pass in {timing['elapsed_sec']}s ({timing['processed_tiles']} tiles).", flush=True)

        if args.save_field_cache:
            cache_path = out_dir / f"cache_{short_name}_fields.npz"
            np.savez_compressed(
                cache_path,
                valid_all=valid_all,
                gt_patch=geom["gt_patch"],
                sup_patch=geom["sup_patch"],
                ok=geom["ok"],
                offsets=np.asarray(ALL_PANEL_OFFSETS, dtype=np.float32),
                **stacks,
            )

        # Evaluate ALL 72 exact FP32 configurations algebraically in ~3 seconds!
        configs_out: dict[str, dict[str, Any]] = {}
        hero_panels: list[tuple[str, np.ndarray, dict[str, Any]]] = []
        hero_set = set(HERO_VISUAL_CONFIGS)

        for cfg_name, weights in DEFAULT_ABLATION_WEIGHTS.items():
            for gate_src in DEFAULT_GATE_SOURCES:
                for alpha in DEFAULT_ALPHAS:
                    # Skip duplicate alpha=0 across self vs r7 (algebraically identical!)
                    if alpha == 0.0 and gate_src == "r7":
                        continue
                    key = f"{cfg_name}|gate={gate_src}|a={alpha:.2f}"
                    comb_stack = reconstruct_ensemble_field(stacks, weights, alpha, gate_source=gate_src)
                    metrics, recto_2d, _ = evaluate_depth_stack_metrics(
                        comb_stack,
                        valid_all,
                        ALL_PANEL_OFFSETS,
                        geom["gt_patch"],
                        geom["sup_patch"],
                        geom["ok"],
                    )
                    # Compact profile storage: keep full depth_profile for hero configs & light summary for sweep
                    is_hero = (cfg_name, alpha, gate_src) in hero_set
                    if not is_hero:
                        metrics = {k: v for k, v in metrics.items() if not k.startswith("depth_profile_")}
                    configs_out[key] = metrics
                    if is_hero:
                        hero_panels.append((f"{cfg_name}\n{gate_src}@{alpha:.2f}", recto_2d, metrics))

        # Render fixed-scale [0, 0.5] comparison PNG
        png_path = out_dir / f"panel_{short_name}_fixed_scale.png"
        render_fixed_scale_comparison(
            geom["gt_patch"],
            geom["sup_patch"],
            hero_panels[:6],
            png_path,
            title=f"{short_name} ({scroll_id}/{seg_id} L{geom['window_provenance']['zarr_level']} {geom['window_provenance']['pixel_size_um']:.2f}um)",
        )
        _sync_file(png_path, args.backup_dir)

        target_payload = {
            "short_name": short_name,
            "window_provenance": geom["window_provenance"],
            "timing": timing,
            "checkpoints": ckpt_hashes,
            "configs": configs_out,
        }
        tmp_json = out_dir / f".panel_{short_name}.json.tmp"
        tmp_json.write_text(json.dumps(target_payload, indent=2) + "\n", encoding="utf-8")
        tmp_json.replace(per_target_json)
        _sync_file(per_target_json, args.backup_dir)
        all_target_results[short_name] = target_payload

        # Print quick top-5 by Local64 AUC for this target
        ranked_t = sorted(configs_out.items(), key=lambda kv: kv[1]["local_64x64_roc_auc"], reverse=True)[:5]
        print(f"  Top-5 configs on {short_name} (by Local64 AUC):", flush=True)
        for k, m in ranked_t:
            print(
                f"    {k:36s} | AUC={m['flattened_roc_auc']:.4f} | L64={m['local_64x64_roc_auc']:.4f} | "
                f"AP={m['flattened_pr_auc']:.4f} | CP={m['pos_depth_contrast_CP']:.2f}x | "
                f"CN={m['neg_depth_contrast_CN']:.2f}x | D0-D4.5={m['ink_sep_localization_gain_D0_minus_D4p5']:+.4f} | "
                f"FWHM={m['pos_fwhm']['fwhm_vox']}",
                flush=True,
            )

        # Run P0.3 PHerc0814 stripe/tiling/branch diagnostic immediately while CT is warm!
        if short_name == "nat936_0814" and not args.skip_0814_diag:
            print("\n================ P0.3 PHerc0814 Stripe, Tiling & Branch Diagnostic ================", flush=True)
            run_0814_stripe_diagnostic(geom, m7, models_and_norms[2][1], device, out_dir, crop_size=args.crop_size, overlap=args.overlap, tta_mode=1)
            _sync_file(out_dir / "diag_0814_stripe_and_tiling.json", args.backup_dir)
            _sync_file(out_dir / "diag_0814_r7_branches.png", args.backup_dir)

    # Aggregate leaderboard across all evaluated targets
    common_keys = sorted(set.intersection(*(set(v["configs"].keys()) for v in all_target_results.values()))) if all_target_results else []
    leaderboard: list[dict[str, Any]] = []
    for key in common_keys:
        aucs = [all_target_results[t]["configs"][key]["flattened_roc_auc"] for t in all_target_results]
        l64s = [all_target_results[t]["configs"][key]["local_64x64_roc_auc"] for t in all_target_results]
        aps = [all_target_results[t]["configs"][key]["flattened_pr_auc"] for t in all_target_results]
        cps = [all_target_results[t]["configs"][key]["pos_depth_contrast_CP"] for t in all_target_results]
        cns = [all_target_results[t]["configs"][key]["neg_depth_contrast_CN"] for t in all_target_results]
        d_gains = [all_target_results[t]["configs"][key]["ink_sep_localization_gain_D0_minus_D4p5"] for t in all_target_results]
        native_targets = [t for t in all_target_results if t.startswith(("nat", "blind"))]
        nat_l64 = float(np.mean([all_target_results[t]["configs"][key]["local_64x64_roc_auc"] for t in native_targets])) if native_targets else float(np.mean(l64s))
        leaderboard.append(
            {
                "config": key,
                "macro_auc": round(float(np.mean(aucs)), 4),
                "macro_local64_auc": round(float(np.mean(l64s)), 4),
                "native_local64_auc": round(nat_l64, 4),
                "macro_ap": round(float(np.mean(aps)), 4),
                "mean_CP": round(float(np.mean(cps)), 3),
                "mean_CN": round(float(np.mean(cns)), 3),
                "mean_D_gain": round(float(np.mean(d_gains)), 5),
                "per_target_local64": {t: all_target_results[t]["configs"][key]["local_64x64_roc_auc"] for t in all_target_results},
                "per_target_auc": {t: all_target_results[t]["configs"][key]["flattened_roc_auc"] for t in all_target_results},
            }
        )
    leaderboard.sort(key=lambda r: (r["native_local64_auc"], r["macro_local64_auc"]), reverse=True)

    summary_path = out_dir / "round7_panel_summary.json"
    summary_payload = {
        "elapsed_min": round((time.time() - t_global) / 60.0, 2),
        "tta_mode": args.tta_mode,
        "tile_mode": args.tile_mode,
        "overlap": args.overlap,
        "checkpoints": ckpt_hashes,
        "locked_windows": locked_windows_out,
        "leaderboard_top20": leaderboard[:20],
        "leaderboard_all": leaderboard,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    _sync_file(summary_path, args.backup_dir)

    print("\n================ FINAL ROUND 7 PANEL LEADERBOARD (TOP 12 BY NATIVE LOCAL64 AUC) ================", flush=True)
    for row in leaderboard[:12]:
        print(
            f"{row['config']:36s} | NatL64={row['native_local64_auc']:.4f} | MacL64={row['macro_local64_auc']:.4f} | "
            f"MacAUC={row['macro_auc']:.4f} | AP={row['macro_ap']:.4f} | CP={row['mean_CP']:.2f}x | CN={row['mean_CN']:.2f}x | Dgain={row['mean_D_gain']:+.4f}",
            flush=True,
        )
    print(f"\nAll panel evaluations finished in {(time.time() - t_global) / 60.0:.1f} min -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
