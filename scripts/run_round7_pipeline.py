"""Round 7 Curated Human-Marked + Native 8.64/9.362 um Pipeline (DINOVOL-640k v3 @ 192^3).

Implements EVERY verified upgrade from the pre-Round 7 technical audit:
1. Domain & Label Goldmine:
   - Official curated human-marked `ink-labels/20260918/` binary strokes with explicit
     `supervision.zarr` (including native 9.362 um `PHerc0139` + L2 `PHercParis4/1667/0139/0841/0500P2`).
   - Exact native 8.640 um (`PHerc0343P`, `PHerc0343`) & 9.366 um (`PHerc0841`) ESRF physics with
     Nov-2026 dual-reader consensus (`reader-v4` + `argus-v3`, disagreements masked out).
   - ~25% confirmed clean-blank papyrus hard negatives to sharpen papyrus fiber rejection.
2. Core Code & Training Fixes:
   - Center-inclusive normal projection (`±1.0` vox, zero center-hole) + validity-aware normals.
   - Per-example `[B]` masked loss normalization (ends 10x dense-cube dominance) + disabled broken
     3D `edge_grad_weight=0.0` + exact binary pass-through for `is_curated` cubes.
   - Frozen backbone prefix & RoPE stay strictly in `.eval()` mode during partial unfreeze.
   - Exact tie-aware ROC-AUC & step-function AP + per-domain held-out validation (`val_native_8.64um`,
     `val_native_9.36um`, `val_native_8.64um_blind`, `val_l2_curated`).
   - Domain-balanced sampling (~48% native ESRF/DLS + ~52% curated human-marked L2/ink3d).
   - Warm-start EMA cleanly from Round 5 champion (`round5_c192_best.pt`, `reset_optimizer=True`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch

from ink3d.compliance import audit_ledger_file
from ink3d.train import train_model

ROUND7_LOSS_KWARGS: dict[str, Any] = {
    "pos_weight": 1.35,
    "low_floor": 0.28,
    "high_ceil": 0.64,
    "mid_weight": 0.12,
    "tversky_alpha": 0.60,
    "tversky_beta": 0.40,
    "edge_grad_weight": 0.0,
    "offsheet_bleed_weight": 0.65,
    "air_neg_weight": 0.35,
    "surface_loss_weight": 0.55,
}

# Target relative sampling mass per training domain (~48% native 8.64/9.36/7.91 + ~52% curated L2/ink3d)
ROUND7_DOMAIN_WEIGHTS: dict[str, float] = {
    "native_9.36um_curated": 2.4,
    "native_8.64um_consensus": 2.0,
    "native_9.36um_consensus": 1.2,
    "native_7.91um_teacher": 0.9,
    "l2_curated": 2.2,
    "l2_curated_plus_ink3d": 1.3,
}


def auto_gpu_profile(requested_crop: int | None = None, *, allow_low_vram: bool = False) -> tuple[int, int, int, str]:
    if not torch.cuda.is_available():
        return (requested_crop or 128), 1, 8, "CPU"
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb < 20.0 and not allow_low_vram:
        raise RuntimeError(
            f"Refusing to train Round 7 192^3 on low-VRAM GPU {name} ({vram_gb:.1f} GB < 20 GB). "
            f"Switch Colab runtime to A100 (High-RAM OFF) or L4 (>= 22.5 GB), or pass --allow-low-vram."
        )
    crop = requested_crop if requested_crop is not None else (192 if vram_gb >= 20.0 else 128)
    if crop >= 192:
        bs, ga = (2, 4) if vram_gb >= 60.0 else (1, 8)
    else:
        bs, ga = (4, 2) if vram_gb >= 38.0 else ((2, 4) if vram_gb >= 14.0 else (1, 8))
    return crop, bs, ga, f"{name} ({vram_gb:.1f} GB)"


def _safe_copy(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    except OSError as exc:
        print(f"[backup warning] failed to copy {src.name} -> {dst}: {exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 7 Curated Human-Marked + Native 8.64/9.362 um Pipeline")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument(
        "--warm-start",
        type=Path,
        required=True,
        help="Champion Round 5 checkpoint (round5_c192_best.pt) to warm-start EMA weights from",
    )
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--allow-low-vram", action="store_true")
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--scale-budget", type=float, default=1.0, help="1.0 -> ~1,870 curated+native audited cubes")
    ap.add_argument("--build-workers", type=int, default=10)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="Auto: 14 on A100/H100 (>=35GB), 12 on L4 (<35GB)")
    ap.add_argument("--unfreeze-blocks", type=int, default=4)
    ap.add_argument("--freeze-dense-head", action="store_true", help="Keep pretrained PointDenseHead frozen")
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--val-scrolls", nargs="*", default=["PHerc0009B", "PHerc0814", "PHerc0306B"])
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive backup dir")
    args = ap.parse_args()

    work = args.work_dir.resolve()
    crop_size, batch_size, grad_accum, gpu_desc = auto_gpu_profile(args.crop_size, allow_low_vram=args.allow_low_vram)
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    epochs = args.epochs if args.epochs is not None else (14 if vram_gb >= 35.0 else 12)
    print(
        f"=== ROUND 7 CURATED + NATIVE 8.64/9.362um PIPELINE | GPU={gpu_desc} | "
        f"crop={crop_size}^3 | bs={batch_size} x accum={grad_accum} | epochs={epochs} ===",
        flush=True,
    )
    print(f"Round 7 loss config: {json.dumps(ROUND7_LOSS_KWARGS)}", flush=True)
    print(f"Round 7 domain weights: {json.dumps(ROUND7_DOMAIN_WEIGHTS)}", flush=True)

    catalog_path = work / "manifests" / "curated_native_v7_catalog.json"
    shards_dir = args.shards_dir or (work / "data" / f"shards_v7_curated_native_c{crop_size}")
    ledger_path = args.ledger or (work / "manifests" / f"training_regions_v7_c{crop_size}.json")
    out_dir = work / "outputs"
    ckpt_r7 = work / "checkpoints" / f"dinovol640k_r7_curated_native_c{crop_size}"

    t0 = time.time()
    if not args.skip_build:
        print(
            f"\n=== Stage 0: Building Round 7 Curated + Native {crop_size}^3 Dataset (scale_budget={args.scale_budget}) ===",
            flush=True,
        )
        sys.path.insert(0, str(work / "scripts"))
        from build_round7_dataset import build_round7_dataset

        build_round7_dataset(
            catalog_path=catalog_path,
            out_dir=shards_dir,
            ledger_path=ledger_path,
            crop_size=crop_size,
            scale_budget=args.scale_budget,
            workers=args.build_workers,
            seed=307,
        )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"Compliance verified: {count} Round 7 {crop_size}^3 cubes, 0 violations.", flush=True)
    if args.backup_dir is not None:
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)

    local_latest = ckpt_r7 / "latest.pt"
    if local_latest.exists():
        print(f"\n=== Resuming interrupted Round 7 run from {local_latest} ===", flush=True)
        resume_from = local_latest
        reset_opt = False
    else:
        if not args.warm_start.exists():
            raise FileNotFoundError(f"Round 5 warm-start checkpoint not found: {args.warm_start}")
        print(f"\n=== Stage 1: Round 7 Curated+Native Fine-Tune (warm-start EMA from {args.warm_start}) ===", flush=True)
        resume_from = args.warm_start
        reset_opt = True

    best_r7 = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_r7,
        ledger_path=ledger_path,
        val_scrolls=args.val_scrolls,
        arch="dinovol",
        freeze_backbone=True,
        unfreeze_last_blocks=args.unfreeze_blocks,
        unfreeze_dense_head=not args.freeze_dense_head,
        backbone_lr_mult=0.08,
        dense_head_lr_mult=0.25,
        crop_size=crop_size,
        grad_checkpoint=True,
        resume_path=resume_from,
        reset_optimizer=reset_opt,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        num_workers=2,
        seed=308,
        use_amp=True,
        scroll_balanced=False,
        domain_weights=ROUND7_DOMAIN_WEIGHTS,
        loss_kwargs=ROUND7_LOSS_KWARGS,
    )

    best_sharp_r7 = ckpt_r7 / "best_sharp.pt"
    sys.path.insert(0, str(work / "scripts"))
    from run_round3_dinovol640k import evaluate_multiscroll

    print("\n=== Stage 2: Multi-Scroll Held-Out Evaluation (best.pt & best_sharp.pt) ===", flush=True)
    evaluate_multiscroll(best_r7, shards_dir, out_dir, args.val_scrolls, tag=f"round7_c{crop_size}_best")
    if best_sharp_r7.exists():
        evaluate_multiscroll(best_sharp_r7, shards_dir, out_dir, args.val_scrolls, tag=f"round7_c{crop_size}_sharp")

    if args.backup_dir is not None:
        _safe_copy(best_r7, args.backup_dir / f"round7_c{crop_size}_best.pt")
        _safe_copy(best_sharp_r7, args.backup_dir / f"round7_c{crop_size}_sharp.pt")
        _safe_copy(ckpt_r7 / "train_history.json", args.backup_dir / "train_history.json")
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)
        for fp in sorted(out_dir.glob("*round7*")):
            if fp.is_file():
                _safe_copy(fp, args.backup_dir / "outputs" / fp.name)
        print(f"Backed up Round 7 checkpoints, ledger, and eval outputs -> {args.backup_dir}", flush=True)

    print(f"\n=== Round 7 ({crop_size}^3) COMPLETE in {(time.time() - t0) / 3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
