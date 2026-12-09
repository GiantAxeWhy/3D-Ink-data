"""Round 4 Dual-Track Runner (Colab A100/H100/L4 `192^3` & Local 2060S Expanded `128^3`).

Auto-adapts crop size, batch size, and grad accumulation to available GPU VRAM:
- Colab H100 / A100 (40-80 GB): native `192^3` (1.80 mm <= 2.5 mm), BF16, batch_size=2, grad_accum=4
- Colab L4 (24 GB):             native `192^3` (1.80 mm <= 2.5 mm), BF16, batch_size=1, grad_accum=8
- RTX 2060 SUPER / T4 (8-16GB): expanded `128^3` (~2,200 zero-drift cubes), FP16, batch_size=1, grad_accum=8

Key Round 4 upgrades over Round 3:
1. Native `192^3` context on Colab (3.4x larger 3D volume matching `dinovol_8um_ps192` pretraining!)
2. Scroll-balanced sampling (`--scroll-balanced`) + 3D PSF blur/unsharp domain-bridge augmentation
   bridging pooled 9.6 um L2 <-> native 8.64 / 9.362 um ESRF scans.
3. Deeper fine-tuning: unfreezes `PointDenseHead` + last 6 ViT blocks + top 2 CNN stages.
4. Supports warm-starting Phase 4B directly from Round 3B `best.pt` on 2060S!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from ink3d.compliance import audit_ledger_file
from ink3d.train import train_model


def auto_gpu_profile(requested_crop: int | None = None) -> tuple[int, int, int, str]:
    if not torch.cuda.is_available():
        return (requested_crop or 128), 1, 8, "CPU"
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if requested_crop is not None:
        crop = requested_crop
    elif vram_gb >= 20.0:
        crop = 192  # Native 640k DINOVOL pretraining size (1.80 mm <= 2.5 mm!)
    else:
        crop = 128
    if crop >= 192:
        bs, ga = (2, 4) if vram_gb >= 60.0 else (1, 8)
    else:
        bs, ga = (4, 2) if vram_gb >= 38.0 else ((2, 4) if vram_gb >= 14.0 else (1, 8))
    return crop, bs, ga, f"{name} ({vram_gb:.1f} GB)"


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 4 Dual-Track DINOVOL-640k v3 Training Pipeline")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--dinovol-ckpt", type=Path, required=True)
    ap.add_argument("--crop-size", type=int, default=None, help="Auto: 192 on >=20GB GPU, 128 on 8-16GB GPU")
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--scale-budget", type=float, default=1.0)
    ap.add_argument("--build-workers", type=int, default=8)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-4a", action="store_true")
    ap.add_argument("--warm-start", type=Path, default=None, help="Optional Round 3B best.pt to warm-start Phase 4B")
    ap.add_argument("--epochs-4a", type=int, default=12)
    ap.add_argument("--epochs-4b", type=int, default=25)
    ap.add_argument("--unfreeze-blocks", type=int, default=6)
    ap.add_argument("--val-scrolls", nargs="*", default=["PHerc0009B", "PHerc0814"])
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive backup dir")
    args = ap.parse_args()

    work = args.work_dir.resolve()
    crop_size, batch_size, grad_accum, gpu_desc = auto_gpu_profile(args.crop_size)
    print(f"=== ROUND 4 PIPELINE | GPU={gpu_desc} | crop={crop_size}^3 | bs={batch_size} x accum={grad_accum} ===", flush=True)

    catalog_path = work / "manifests" / "zerodrift_v3_catalog.json"
    shards_dir = args.shards_dir or (work / "data" / f"shards_v4_zerodrift_c{crop_size}")
    ledger_path = args.ledger or (work / "manifests" / f"training_regions_v4_c{crop_size}.json")
    out_dir = work / "outputs"
    ckpt_4a = work / "checkpoints" / f"dinovol640k_r4_c{crop_size}_phase4a"
    ckpt_4b = work / "checkpoints" / f"dinovol640k_r4_c{crop_size}_phase4b"

    t0 = time.time()
    if not args.skip_build:
        print(f"\n=== Stage 0: Building Zero-Drift {crop_size}^3 Dataset (scale_budget={args.scale_budget}) ===", flush=True)
        sys.path.insert(0, str(work / "scripts"))
        from build_zerodrift_v3_dataset import build_dataset

        build_dataset(
            catalog_path=catalog_path,
            out_dir=shards_dir,
            ledger_path=ledger_path,
            crop_size=crop_size,
            scale_budget=args.scale_budget,
            workers=args.build_workers,
            seed=104,
        )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"Compliance verified: {count} zero-drift {crop_size}^3 cubes, 0 violations.", flush=True)

    sys.path.insert(0, str(work / "scripts"))
    from run_round3_dinovol640k import evaluate_multiscroll

    if args.warm_start is not None and args.warm_start.exists():
        print(f"\n=== Warm-starting directly into Phase 4B from {args.warm_start} ===", flush=True)
        best_4a = args.warm_start
    elif not args.skip_4a:
        print(f"\n=== Phase 4A: Frozen DINOVOL-640k v3 + PointDenseHead ({crop_size}^3, scroll-balanced) ===", flush=True)
        best_4a = train_model(
            shards_dir=shards_dir,
            out_dir=ckpt_4a,
            ledger_path=ledger_path,
            val_scrolls=args.val_scrolls,
            arch="dinovol",
            dinovol_ckpt=args.dinovol_ckpt,
            freeze_backbone=True,
            unfreeze_last_blocks=0,
            unfreeze_dense_head=False,
            crop_size=crop_size,
            grad_checkpoint=True,
            epochs=args.epochs_4a,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lr=5e-4,
            weight_decay=1e-4,
            num_workers=2,
            seed=104,
            use_amp=True,
            scroll_balanced=True,
        )
        evaluate_multiscroll(best_4a, shards_dir, out_dir, args.val_scrolls, tag=f"round4a_c{crop_size}")
        if args.backup_dir is not None:
            import shutil

            args.backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_4a, args.backup_dir / f"round4a_c{crop_size}_best.pt")
            shutil.copy2(ledger_path, args.backup_dir / ledger_path.name)
            print(f"Backed up Phase 4A checkpoint & ledger -> {args.backup_dir}", flush=True)
    else:
        best_4a = ckpt_4a / "best.pt"

    print(
        f"\n=== Phase 4B: Fine-Tuning PointDenseHead + Last {args.unfreeze_blocks} ViT Blocks + Top CNN Stages ({crop_size}^3) ===",
        flush=True,
    )
    best_4b = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_4b,
        ledger_path=ledger_path,
        val_scrolls=args.val_scrolls,
        arch="dinovol",
        dinovol_ckpt=args.dinovol_ckpt,
        freeze_backbone=True,
        unfreeze_last_blocks=args.unfreeze_blocks,
        unfreeze_dense_head=True,
        backbone_lr_mult=0.10,
        dense_head_lr_mult=0.25,
        crop_size=crop_size,
        grad_checkpoint=True,
        resume_path=best_4a,
        epochs=args.epochs_4b,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=1.2e-4,
        weight_decay=2e-4,
        num_workers=2,
        seed=105,
        use_amp=True,
        scroll_balanced=True,
    )
    evaluate_multiscroll(best_4b, shards_dir, out_dir, args.val_scrolls, tag=f"round4b_c{crop_size}")

    if args.backup_dir is not None:
        import shutil

        args.backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_4b, args.backup_dir / f"round4b_c{crop_size}_best.pt")
        shutil.copy2(ledger_path, args.backup_dir / ledger_path.name)
        print(f"Backed up best checkpoint & ledger -> {args.backup_dir}", flush=True)

    print(f"\n=== Round 4 ({crop_size}^3) COMPLETE in {(time.time() - t0) / 3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
