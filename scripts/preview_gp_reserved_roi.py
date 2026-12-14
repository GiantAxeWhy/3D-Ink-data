"""Strictly INFERENCE-ONLY qualitative preview on official Grand Prize reserved top-thirds.

Official Vesuvius Challenge 3D Ink Detection Prize compliance note:
- Inference-only visual inspection on reserved top-third regions is explicitly permitted.
- NEVER train, fine-tune, distill, pseudo-label, or tune hyperparameters on these regions.
- Uses ONLY `ink3d.infer.run_volume_inference` with crop-local normalization, <= 2.5 mm crops,
  and 3D Gaussian-weighted tile blending (zero segmentation, mesh, or external context).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ink3d.infer import run_volume_inference
from ink3d.zarr_io import open_ome_zarr_array, read_subvolume_padded


def find_dense_papyrus_roi(
    vol: Any,
    *,
    z_reserved_min: int,
    z_reserved_max: int,
    roi_zyx: tuple[int, int, int],
    z_fraction: float = 0.35,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Locate a dense papyrus wrap block strictly inside [z_reserved_min, z_reserved_max).

    Probes a small 3x3 grid around the volume center using ONLY raw CT intensity variance/nonzero
    ratio — zero segmentation or mesh files are accessed.
    """
    Z, Y, X = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    dz, dy, dx = roi_zyx
    z_span = max(1, min(Z, z_reserved_max) - z_reserved_min - dz)
    z0 = int(z_reserved_min + round(z_span * z_fraction))
    z0 = max(z_reserved_min, min(z0, min(Z, z_reserved_max) - dz))

    best_score = -1.0
    best_yx = (max(0, (Y - dy) // 2), max(0, (X - dx) // 2))
    cy_base = Y // 2
    cx_base = X // 2
    step_y = max(dy, Y // 6)
    step_x = max(dx, X // 6)

    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            y0 = max(0, min(Y - dy, cy_base + oy * step_y - dy // 2))
            x0 = max(0, min(X - dx, cx_base + ox * step_x - dx // 2))
            probe = read_subvolume_padded(
                vol,
                z0 + dz // 2 - 4,
                z0 + dz // 2 + 4,
                y0 + dy // 4,
                y0 + (3 * dy) // 4,
                x0 + dx // 4,
                x0 + (3 * dx) // 4,
            )
            nz = float(np.mean(probe > 0))
            if nz < 0.25:
                continue
            vals = probe[probe > 0].astype(np.float32)
            # Prefer dense papyrus interior (high nonzero coverage + strong sheet contrast)
            score = nz * float(np.std(vals))
            if score > best_score:
                best_score = score
                best_yx = (y0, x0)

    y0, x0 = best_yx
    return (z0, z0 + dz), (y0, y0 + dy), (x0, x0 + dx)


def render_preview_sheet(
    ct_roi: np.ndarray,
    ink_u8: np.ndarray,
    *,
    scroll_id: str,
    volume_id: str,
    pixel_size_um: float,
    z_range: tuple[int, int],
    y_range: tuple[int, int],
    x_range: tuple[int, int],
    crop_size: int,
    out_png: Path,
) -> dict[str, Any]:
    """Save a 6-panel 3D CT + predicted ink inspection figure (axial/coronal/sagittal + slab MIPs)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink = ink_u8.astype(np.float32) / 255.0
    dz, dy, dx = ct_roi.shape
    zc, yc, xc = dz // 2, dy // 2, dx // 2

    def _norm_ct(arr: np.ndarray) -> np.ndarray:
        nz = arr[arr > 0]
        if nz.size == 0:
            return np.zeros_like(arr, dtype=np.float32)
        lo, hi = np.percentile(nz, [2.0, 99.0])
        return np.clip((arr.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=160)
    fig.suptitle(
        f"INFERENCE-ONLY GP Reserved Preview: {scroll_id} ({volume_id}, {pixel_size_um:.3f} um) | "
        f"z=[{z_range[0]},{z_range[1]}) y=[{y_range[0]},{y_range[1]}) x=[{x_range[0]},{x_range[1]}) | crop={crop_size}^3",
        fontsize=11,
        fontweight="bold",
    )

    # Row 1: Orthogonal CT + translucent ink overlay
    views = [
        (f"Axial XY (z={z_range[0] + zc})", _norm_ct(ct_roi[zc]), ink[zc]),
        (f"Coronal ZY (x={x_range[0] + xc})", _norm_ct(ct_roi[:, :, xc]), ink[:, :, xc]),
        (f"Sagittal ZX (y={y_range[0] + yc})", _norm_ct(ct_roi[:, yc, :]), ink[:, yc, :]),
    ]
    for ax, (title, ct2d, ink2d) in zip(axes[0], views):
        ax.imshow(ct2d, cmap="gray", vmin=0.0, vmax=1.0)
        ax.imshow(np.ma.masked_where(ink2d < 0.20, ink2d), cmap="inferno", vmin=0.15, vmax=0.85, alpha=0.72)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    # Row 2: Thin-slab Ink MIPs (reveals sheet-localized strokes & letterforms without segmentation)
    slab = min(24, dz // 4)
    mip_z = ink[max(0, zc - slab) : min(dz, zc + slab)].max(axis=0)
    mip_y = ink[:, max(0, yc - slab) : min(dy, yc + slab), :].max(axis=1)
    mip_x = ink[:, :, max(0, xc - slab) : min(dx, xc + slab)].max(axis=2)
    mips = [
        (f"Ink MIP Axial (±{slab} z-slices)", mip_z),
        (f"Ink MIP Sagittal (±{slab} y-slices)", mip_y),
        (f"Ink MIP Coronal (±{slab} x-slices)", mip_x),
    ]
    for ax, (title, m) in zip(axes[1], mips):
        im = ax.imshow(m, cmap="magma", vmin=0.0, vmax=0.85)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png)
    plt.close(fig)

    nz_mask = ct_roi > 0
    nz_ink = ink[nz_mask] if np.any(nz_mask) else ink.ravel()
    return {
        "scroll_id": scroll_id,
        "volume_id": volume_id,
        "pixel_size_um": pixel_size_um,
        "z_range": list(z_range),
        "y_range": list(y_range),
        "x_range": list(x_range),
        "nonzero_ct_fraction": float(np.mean(nz_mask)),
        "ink_mean_on_papyrus": float(np.mean(nz_ink)),
        "ink_p95_on_papyrus": float(np.percentile(nz_ink, 95.0)),
        "ink_p99_on_papyrus": float(np.percentile(nz_ink, 99.0)),
        "ink_frac_ge_050": float(np.mean(nz_ink >= 0.50)),
        "preview_png": str(out_png),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Inference-only preview on official GP reserved scroll top-thirds")
    ap.add_argument("--reserved-manifest", type=Path, default=Path("manifests/reserved_regions.json"))
    ap.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    ap.add_argument("--ensemble-weights", type=float, nargs="+", default=None)
    ap.add_argument("--scroll-ids", nargs="+", default=["PHerc0125", "PHerc0211", "PHerc0800"])
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gp_reserved_preview"))
    ap.add_argument("--roi-zyx", type=int, nargs=3, default=[192, 512, 512], metavar=("DZ", "DY", "DX"))
    ap.add_argument("--crop-size", type=int, default=None)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--tta-mode", type=int, choices=(1, 4, 8), default=4)
    ap.add_argument("--surface-gate-alpha", type=float, default=0.20)
    ap.add_argument("--surface-gate-member-index", type=int, default=None)
    ap.add_argument("--tile-mode", choices=("legacy", "centered", "global_lattice"), default="centered")
    args = ap.parse_args()

    manifest = json.loads(args.reserved_manifest.read_text(encoding="utf-8"))
    by_scroll = {
        v["scroll_id"]: v
        for v in manifest["volumes"]
        if v.get("is_primary_gp_eval_volume", False)
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []

    for sid in args.scroll_ids:
        if sid not in by_scroll:
            raise ValueError(f"Scroll {sid!r} not found in {args.reserved_manifest}")
        meta = by_scroll[sid]
        url = meta["ome_zarr_url"]
        px_um = float(meta["pixel_size_um"])
        vol = open_ome_zarr_array(url, level=0)

        z_range, y_range, x_range = find_dense_papyrus_roi(
            vol,
            z_reserved_min=int(meta["z_reserved_min"]),
            z_reserved_max=int(meta["z_reserved_max_exclusive"]),
            roi_zyx=tuple(int(v) for v in args.roi_zyx),
        )
        print(
            f"\n=== [INFERENCE-ONLY] {sid} ({meta['volume_id']} @ {px_um} um) "
            f"ROI z={z_range} y={y_range} x={x_range} ===",
            flush=True,
        )

        out_zarr = args.out_dir / f"{sid}_{meta['volume_id']}_preview_ink.zarr"
        summary = run_volume_inference(
            input_zarr=url,
            checkpoint_path=args.checkpoint,
            output_zarr=out_zarr,
            ensemble_weights=args.ensemble_weights,
            pixel_size_um=px_um,
            crop_size=args.crop_size,
            overlap=args.overlap,
            z_range=z_range,
            y_range=y_range,
            x_range=x_range,
            level=0,
            tta_mode=args.tta_mode,
            surface_gate_alpha=args.surface_gate_alpha,
            surface_gate_member_index=args.surface_gate_member_index,
            tile_mode=args.tile_mode,
        )

        ct_roi = read_subvolume_padded(vol, z_range[0], z_range[1], y_range[0], y_range[1], x_range[0], x_range[1])
        pred_arr = open_ome_zarr_array(out_zarr, level=0)
        ink_u8 = np.asarray(pred_arr[:], dtype=np.uint8)

        out_png = args.out_dir / f"gp_preview_{sid}_{meta['volume_id']}.png"
        stats = render_preview_sheet(
            ct_roi,
            ink_u8,
            scroll_id=sid,
            volume_id=str(meta["volume_id"]),
            pixel_size_um=px_um,
            z_range=z_range,
            y_range=y_range,
            x_range=x_range,
            crop_size=int(summary["crop_size"]),
            out_png=out_png,
        )
        stats["inference_summary"] = summary
        reports.append(stats)
        print(json.dumps(stats, indent=2), flush=True)

    report_path = args.out_dir / "gp_preview_summary.json"
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\nSaved GP inference-only preview report -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
