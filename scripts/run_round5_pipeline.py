"""Round 5 Stroke-Sharpening Pipeline (Native 192^3, 2x Zero-Drift Data, Warm-Start from Round 4B).

Targets the remaining Round 4B bottlenecks discovered on wide-field 5 mm unseen-scroll evaluation
(`PHerc0009B AUC=0.8116`, `PHerc0814 AUC=0.6893`, `sheet contrast=1.93x / 1.66x`):
1. Asymmetric Tversky loss (`alpha=0.65, beta=0.35`) penalizes intra-letter false positives 1.86x
   harder than false negatives, preventing blobby stroke fill-in inside Greek letter loops.
2. 3D masked spatial gradient / edge-sharpness L1 loss (`edge_grad_weight=0.35`) sharpens stroke
   transitions in 3D without altering crop-local inference rules.
3. Tighter teacher de-smoothing (`low_floor=0.30, high_ceil=0.68, pos_weight=1.35`) + stronger
   off-sheet anti-bleeding (`offsheet_bleed_weight=0.80`) + surface supervision (`0.55`).
4. 2x native `192^3` zero-drift dataset (`scale_budget=1.5` -> ~1,800 audited cubes across 8 scrolls)
   with reduced overfitting capacity (`unfreeze_last_blocks=4`, `lr=4.5e-5`, `weight_decay=1e-3`,
   `ema_decay=0.996`) warm-started cleanly from Round 4B champion EMA weights (`reset_optimizer=True`).
5. Tracks & saves BOTH `best.pt` (highest macro unseen-scroll ROC-AUC) and `best_sharp.pt`
   (`val_auc + 0.15 * val_surf_dice - 0.10 * val_off_bleed`).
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

ROUND5_LOSS_KWARGS: dict[str, Any] = {
    "pos_weight": 1.35,
    "low_floor": 0.30,
    "high_ceil": 0.68,
    "mid_weight": 0.12,
    "tversky_alpha": 0.65,
    "tversky_beta": 0.35,
    "edge_grad_weight": 0.35,
    "offsheet_bleed_weight": 0.80,
    "air_neg_weight": 0.35,
    "surface_loss_weight": 0.55,
}


def auto_gpu_profile(requested_crop: int | None = None) -> tuple[int, int, int, str]:
    if not torch.cuda.is_available():
        return (requested_crop or 128), 1, 8, "CPU"
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if requested_crop is not None:
        crop = requested_crop
    elif vram_gb >= 20.0:
        crop = 192  # Native 640k DINOVOL pretraining size (1.80 mm <= 2.5 mm)
    else:
        crop = 128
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
    ap = argparse.ArgumentParser(description="Round 5 Stroke-Sharpening DINOVOL-640k v3 Pipeline")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument(
        "--warm-start",
        type=Path,
        required=True,
        help="Champion Round 4B checkpoint (e.g. round4b_c192_best.pt) to warm-start EMA weights from",
    )
    ap.add_argument("--crop-size", type=int, default=None, help="Auto: 192 on >=20GB GPU, 128 on 8-16GB GPU")
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--scale-budget", type=float, default=1.5, help="1.5 -> ~1,800 zero-drift cubes (2x Round 4)")
    ap.add_argument("--build-workers", type=int, default=10)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="Auto: 16 on A100/H100 (>=35GB), 14 on L4 (<35GB)")
    ap.add_argument("--unfreeze-blocks", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4.5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--val-scrolls", nargs="*", default=["PHerc0009B", "PHerc0814"])
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive backup dir")
    args = ap.parse_args()

    work = args.work_dir.resolve()
    crop_size, batch_size, grad_accum, gpu_desc = auto_gpu_profile(args.crop_size)
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    epochs = args.epochs if args.epochs is not None else (16 if vram_gb >= 35.0 else 14)
    print(
        f"=== ROUND 5 STROKE-SHARPENING PIPELINE | GPU={gpu_desc} | "
        f"crop={crop_size}^3 | bs={batch_size} x accum={grad_accum} | epochs={epochs} ===",
        flush=True,
    )
    print(f"Round 5 loss config: {json.dumps(ROUND5_LOSS_KWARGS)}", flush=True)

    catalog_path = work / "manifests" / "zerodrift_v3_catalog.json"
    shards_dir = args.shards_dir or (work / "data" / f"shards_v5_zerodrift_c{crop_size}")
    ledger_path = args.ledger or (work / "manifests" / f"training_regions_v5_c{crop_size}.json")
    out_dir = work / "outputs"
    ckpt_r5 = work / "checkpoints" / f"dinovol640k_r5_c{crop_size}_sharpen"

    t0 = time.time()
    if not args.skip_build:
        print(
            f"\n=== Stage 0: Building 2x Zero-Drift {crop_size}^3 Dataset (scale_budget={args.scale_budget}) ===",
            flush=True,
        )
        sys.path.insert(0, str(work / "scripts"))
        from build_zerodrift_v3_dataset import build_dataset

        build_dataset(
            catalog_path=catalog_path,
            out_dir=shards_dir,
            ledger_path=ledger_path,
            crop_size=crop_size,
            scale_budget=args.scale_budget,
            workers=args.build_workers,
            seed=105,
        )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"Compliance verified: {count} zero-drift {crop_size}^3 cubes, 0 violations.", flush=True)
    if args.backup_dir is not None:
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)

    local_latest = ckpt_r5 / "latest.pt"
    if local_latest.exists():
        print(f"\n=== Resuming interrupted Round 5 run from {local_latest} ===", flush=True)
        resume_from = local_latest
        reset_opt = False
    else:
        if not args.warm_start.exists():
            raise FileNotFoundError(f"Round 4B warm-start checkpoint not found: {args.warm_start}")
        print(f"\n=== Stage 1: Round 5 Stroke-Sharpening Fine-Tune (warm-start EMA from {args.warm_start}) ===", flush=True)
        resume_from = args.warm_start
        reset_opt = True

    best_r5 = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_r5,
        ledger_path=ledger_path,
        val_scrolls=args.val_scrolls,
        arch="dinovol",
        freeze_backbone=True,
        unfreeze_last_blocks=args.unfreeze_blocks,
        unfreeze_dense_head=True,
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
        seed=106,
        use_amp=True,
        scroll_balanced=True,
        loss_kwargs=ROUND5_LOSS_KWARGS,
    )

    best_sharp_r5 = ckpt_r5 / "best_sharp.pt"
    sys.path.insert(0, str(work / "scripts"))
    from run_round3_dinovol640k import evaluate_multiscroll

    print("\n=== Stage 2: Multi-Scroll Held-Out Evaluation (best.pt & best_sharp.pt) ===", flush=True)
    evaluate_multiscroll(best_r5, shards_dir, out_dir, args.val_scrolls, tag=f"round5_c{crop_size}_best")
    if best_sharp_r5.exists():
        evaluate_multiscroll(best_sharp_r5, shards_dir, out_dir, args.val_scrolls, tag=f"round5_c{crop_size}_sharp")

    if args.backup_dir is not None:
        _safe_copy(best_r5, args.backup_dir / f"round5_c{crop_size}_best.pt")
        _safe_copy(best_sharp_r5, args.backup_dir / f"round5_c{crop_size}_sharp.pt")
        _safe_copy(ckpt_r5 / "train_history.json", args.backup_dir / "train_history.json")
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)
        for fp in sorted(out_dir.glob("*round5*")):
            if fp.is_file():
                _safe_copy(fp, args.backup_dir / "outputs" / fp.name)
        print(f"Backed up Round 5 checkpoints, ledger, and eval outputs -> {args.backup_dir}", flush=True)

    print(f"\n=== Round 5 ({crop_size}^3) COMPLETE in {(time.time() - t0) / 3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
