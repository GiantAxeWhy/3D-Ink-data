"""Unattended 24-hour dataset-build + training + held-out inference runner for RTX 2060 Super (8 GB).

Stages (all crash-safe and resumable):
1. Stream & project verified 128^3 3D training cubes across 6 zero-leakage 7.9-9.4 um scrolls
   (auto-skips already-built cubes and audits zero overlap with the 13 reserved GP regions).
2. Train multi-task `InkSurfaceResUNet3D` (FP16 AMP + gradient checkpointing + EMA) holding out
   entire scroll `PHerc0814` for cross-scroll generalization validation.
3. Run rule-compliant z-ROI 3D inference on a held-out region of `PHerc0814` and export a quick
   MIP preview PNG so progress can be inspected immediately.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from ink3d.compliance import audit_ledger_file
from ink3d.dataset_builder import build_dataset_from_catalog
from ink3d.infer import run_volume_inference
from ink3d.train import train_model


def main() -> int:
    ap = argparse.ArgumentParser(description="24h unattended Vesuvius 3D Ink pipeline for 8 GB GPU")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--base-channels", type=int, default=32)
    ap.add_argument("--max-segments-per-scroll", type=int, default=10)
    ap.add_argument("--cubes-per-segment", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    work = args.work_dir.resolve()
    catalog_path = work / "manifests" / "training_catalog.json"
    shards_dir = work / "data" / f"shards_c{args.crop_size}"
    ledger_path = work / "manifests" / "training_regions_used.json"
    ckpt_dir = work / "checkpoints" / f"resunet3d_c{args.crop_size}_b{args.base_channels}_2060s"
    out_zarr = work / "outputs" / f"pherc0814_val_roi_c{args.crop_size}.zarr"

    t0 = time.time()
    print(f"=== [24h Runner] work_dir={work} | crop={args.crop_size}^3 | base_ch={args.base_channels} ===", flush=True)

    # Stage 1: Build verified 3D training cubes (resumable)
    if not args.skip_build:
        print("\n=== Stage 1: Streaming & projecting 3D training cubes from S3 ===", flush=True)
        build_dataset_from_catalog(
            catalog_path=catalog_path,
            out_dir=shards_dir,
            ledger_path=ledger_path,
            scroll_ids=["PHerc0139", "PHerc0814", "PHerc0500P2", "PHerc0841", "PHerc0009B", "PHerc0172"],
            crop_size=args.crop_size,
            max_segments_per_scroll=args.max_segments_per_scroll,
            cubes_per_segment=args.cubes_per_segment,
            seed=42,
            use_surface_prediction_fusion=True,
        )

    n_audited, violations = audit_ledger_file(ledger_path)
    if violations:
        print(f"FATAL: Compliance audit failed: {violations[:5]}", file=sys.stderr, flush=True)
        return 1
    print(f"Stage 1 verified: {n_audited} audited cubes, 0 violations ({(time.time()-t0)/60:.1f} min elapsed).", flush=True)

    # Stage 2: Train multi-task 3D ResUNet with gradient checkpointing + FP16 + EMA
    print("\n=== Stage 2: Training InkSurfaceResUNet3D on RTX 2060 Super ===", flush=True)
    latest_ckpt = ckpt_dir / "latest.pt"
    best_pt = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_dir,
        ledger_path=ledger_path,
        val_scrolls=["PHerc0814"],
        crop_size=args.crop_size,
        base_channels=args.base_channels,
        grad_checkpoint=True,
        resume_path=latest_ckpt if latest_ckpt.exists() else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        num_workers=args.num_workers,
        seed=42,
        use_amp=True,
    )

    # Stage 3: Run rule-compliant z-ROI inference on held-out PHerc0814
    print("\n=== Stage 3: Running held-out z-ROI 3D inference on PHerc0814 ===", flush=True)
    summary = run_volume_inference(
        input_zarr="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr",
        checkpoint_path=best_pt,
        output_zarr=out_zarr,
        pixel_size_um=9.362,
        crop_size=args.crop_size,
        overlap=0.25,
        z_range=(9000, 9256),
        y_range=(2000, 2512),
        x_range=(2000, 2512),
        surface_gate_alpha=0.25,
    )
    print(f"Inference summary: {summary}", flush=True)

    # Export quick MIP PNG preview if matplotlib is available
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import zarr

        pred = zarr.open(str(out_zarr / "0"), mode="r")[:]
        png_path = work / "outputs" / f"pherc0814_val_roi_c{args.crop_size}_mip.png"
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(pred.max(axis=0), cmap="inferno")
        axes[0].set_title(f"PHerc0814 Held-Out XY MIP (max={int(pred.max())})")
        axes[1].imshow(pred[pred.shape[0] // 2], cmap="inferno")
        axes[1].set_title("Mid-Z Slice")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(png_path, dpi=150)
        plt.close(fig)
        print(f"Saved preview PNG -> {png_path}", flush=True)
    except Exception as exc:
        print(f"Skipped PNG preview: {exc}", flush=True)

    print(f"=== [24h Runner] ALL STAGES COMPLETE in {(time.time()-t0)/3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
