"""Round 6 Heterogeneous 4-Skip Backbone Pipeline (`DINOVOL-305k v2` Native 192^3 Stroke-Sharpening).

Trains a truly heterogeneous second foundation architecture alongside Round 5 (`DINOVOL-640k v3`,
3-skip, embed_dim=480, AxialRoPE) for standalone comparison AND fixed-weight cross-architecture
ensemble inference (`0.55 x Round 5 + 0.45 x Round 6`, strictly <= 2.5 mm crop-local):
  - Whitelisted backbone: `scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt`
    (`v2`, `embed_dim=288`, 4 CNN skips `/1, /2, /4, /8`, `MixedRopePositionEmbedding`, 256-d `PointDenseHead`)
  - 2x zero-drift native `192^3` dataset (`scale_budget=1.5`, ~1,777 audited cubes, fresh seed=206, 0 violations)
  - Proven Round 5 stroke-sharpening loss (`Tversky 0.65/0.35 + 3D spatial edge gradient 0.35 + bleed 0.80`)
  - Phase 6A (frozen backbone + PointDenseHead, 8 epochs) -> Phase 6B (unfreeze PointDenseHead +
    last 6 ViT blocks + top 2 CNN stages, 12 epochs on L4 / 14 epochs on A100+, EMA warm-start)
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

ROUND6_LOSS_KWARGS: dict[str, Any] = {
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


def auto_gpu_profile(requested_crop: int | None = None) -> tuple[int, int, int, float, str]:
    if not torch.cuda.is_available():
        return (requested_crop or 128), 1, 8, 0.0, "CPU"
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if requested_crop is not None:
        crop = requested_crop
    elif vram_gb >= 20.0:
        crop = 192  # Native 1.80 mm <= 2.5 mm crop (fits easily in L4 22.5 GB for 288-d v2!)
    else:
        crop = 128
    if crop >= 192:
        bs, ga = (2, 4) if vram_gb >= 38.0 else (1, 8)
    else:
        bs, ga = (4, 2) if vram_gb >= 38.0 else ((2, 4) if vram_gb >= 14.0 else (1, 8))
    return crop, bs, ga, vram_gb, f"{name} ({vram_gb:.1f} GB)"


def _safe_copy(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    except OSError as exc:
        print(f"[backup warning] failed to copy {src.name} -> {dst}: {exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 6 Heterogeneous DINOVOL-305k v2 4-Skip 192^3 Pipeline")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument(
        "--dinovol-ckpt",
        type=Path,
        required=True,
        help="Path to whitelisted DINOVOL-305k v2 checkpoint (teacher_305k.pt)",
    )
    ap.add_argument("--crop-size", type=int, default=None, help="Auto: 192 on >=20GB GPU, 128 on 8-16GB GPU")
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--scale-budget", type=float, default=1.5, help="1.5 -> ~1,777 zero-drift 192^3 cubes")
    ap.add_argument("--build-workers", type=int, default=10)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-6a", action="store_true")
    ap.add_argument("--epochs-6a", type=int, default=8)
    ap.add_argument("--epochs-6b", type=int, default=None, help="Auto: 14 on A100/H100 (>=35GB), 12 on L4 (<35GB)")
    ap.add_argument("--unfreeze-blocks", type=int, default=6)
    ap.add_argument("--lr-6a", type=float, default=5e-4)
    ap.add_argument("--lr-6b", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--val-scrolls", nargs="*", default=["PHerc0009B", "PHerc0814"])
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive backup dir")
    args = ap.parse_args()

    work = args.work_dir.resolve()
    crop_size, batch_size, grad_accum, vram_gb, gpu_desc = auto_gpu_profile(args.crop_size)
    epochs_6b = args.epochs_6b if args.epochs_6b is not None else (14 if vram_gb >= 35.0 else 12)
    print(
        f"=== ROUND 6 HETEROGENEOUS DINOVOL-305k v2 PIPELINE | GPU={gpu_desc} | "
        f"crop={crop_size}^3 | bs={batch_size} x accum={grad_accum} | 6A={args.epochs_6a}ep -> 6B={epochs_6b}ep ===",
        flush=True,
    )
    print(f"Round 6 loss config: {json.dumps(ROUND6_LOSS_KWARGS)}", flush=True)

    catalog_path = work / "manifests" / "zerodrift_v3_catalog.json"
    shards_dir = args.shards_dir or (work / "data" / f"shards_v6_zerodrift_c{crop_size}")
    ledger_path = args.ledger or (work / "manifests" / f"training_regions_v6_c{crop_size}.json")
    out_dir = work / "outputs"
    ckpt_6a = work / "checkpoints" / f"dinovol305k_r6_c{crop_size}_phase6a"
    ckpt_6b = work / "checkpoints" / f"dinovol305k_r6_c{crop_size}_phase6b"

    t0 = time.time()
    if not args.skip_build:
        print(
            f"\n=== Stage 0: Building 2x Zero-Drift {crop_size}^3 Dataset (scale_budget={args.scale_budget}, seed=206) ===",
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
            seed=206,
        )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"Compliance verified: {count} zero-drift {crop_size}^3 cubes, 0 violations.", flush=True)
    if args.backup_dir is not None:
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)

    sys.path.insert(0, str(work / "scripts"))
    from run_round3_dinovol640k import evaluate_multiscroll

    local_6b_latest = ckpt_6b / "latest.pt"
    if local_6b_latest.exists():
        print(f"\n=== Resuming interrupted Phase 6B directly from {local_6b_latest} ===", flush=True)
        resume_6b = local_6b_latest
        reset_opt_6b = False
    else:
        if not args.skip_6a and not (ckpt_6a / "best.pt").exists():
            print(
                f"\n=== Phase 6A: Frozen DINOVOL-305k v2 (4-skip, 288-d) + PointDenseHead ({crop_size}^3) ===",
                flush=True,
            )
            best_6a = train_model(
                shards_dir=shards_dir,
                out_dir=ckpt_6a,
                ledger_path=ledger_path,
                val_scrolls=args.val_scrolls,
                arch="dinovol",
                dinovol_ckpt=args.dinovol_ckpt,
                freeze_backbone=True,
                unfreeze_last_blocks=0,
                unfreeze_dense_head=False,
                crop_size=crop_size,
                grad_checkpoint=True,
                resume_path=(ckpt_6a / "latest.pt") if (ckpt_6a / "latest.pt").exists() else None,
                epochs=args.epochs_6a,
                batch_size=batch_size,
                grad_accum=grad_accum,
                lr=args.lr_6a,
                weight_decay=2e-4,
                ema_decay=0.994,
                num_workers=2,
                seed=206,
                use_amp=True,
                scroll_balanced=True,
                loss_kwargs=ROUND6_LOSS_KWARGS,
            )
            evaluate_multiscroll(best_6a, shards_dir, out_dir, args.val_scrolls, tag=f"round6a_305k_c{crop_size}")
            if args.backup_dir is not None:
                _safe_copy(best_6a, args.backup_dir / f"round6a_305k_c{crop_size}_best.pt")
                _safe_copy(ckpt_6a / "train_history.json", args.backup_dir / "train_history_6a.json")
                _safe_copy(ledger_path, args.backup_dir / ledger_path.name)
                print(f"Backed up Phase 6A checkpoint & ledger -> {args.backup_dir}", flush=True)
        else:
            best_6a = ckpt_6a / "best.pt"
            if not best_6a.exists():
                raise FileNotFoundError(f"Phase 6A checkpoint missing: {best_6a}")
        resume_6b = best_6a
        reset_opt_6b = True

    print(
        f"\n=== Phase 6B: Fine-Tuning 305k v2 PointDenseHead + Last {args.unfreeze_blocks} ViT Blocks + Top 2 CNN Stages ({crop_size}^3) ===",
        flush=True,
    )
    best_6b = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_6b,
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
        resume_path=resume_6b,
        reset_optimizer=reset_opt_6b,
        epochs=epochs_6b,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=args.lr_6b,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        num_workers=2,
        seed=207,
        use_amp=True,
        scroll_balanced=True,
        loss_kwargs=ROUND6_LOSS_KWARGS,
    )

    best_sharp_6b = ckpt_6b / "best_sharp.pt"
    print("\n=== Stage 2: Multi-Scroll Held-Out Evaluation (best.pt & best_sharp.pt) ===", flush=True)
    evaluate_multiscroll(best_6b, shards_dir, out_dir, args.val_scrolls, tag=f"round6b_305k_c{crop_size}_best")
    if best_sharp_6b.exists():
        evaluate_multiscroll(best_sharp_6b, shards_dir, out_dir, args.val_scrolls, tag=f"round6b_305k_c{crop_size}_sharp")

    if args.backup_dir is not None:
        _safe_copy(best_6b, args.backup_dir / f"round6b_305k_c{crop_size}_best.pt")
        _safe_copy(best_sharp_6b, args.backup_dir / f"round6b_305k_c{crop_size}_sharp.pt")
        _safe_copy(ckpt_6b / "train_history.json", args.backup_dir / "train_history_6b.json")
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)
        for fp in sorted(out_dir.glob("*round6*")):
            if fp.is_file():
                _safe_copy(fp, args.backup_dir / "outputs" / fp.name)
        print(f"Backed up Round 6 checkpoints, ledger, and eval outputs -> {args.backup_dir}", flush=True)

    print(f"\n=== Round 6 ({crop_size}^3) COMPLETE in {(time.time() - t0) / 3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
