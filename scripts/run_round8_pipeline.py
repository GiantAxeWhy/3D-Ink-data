"""Round 8 Controlled Correction & Direct-Recto Supervision Pipeline (`DINOVOL-305k v2` & `DINOVOL-640k v3 @ 192^3`).

Implements Section B1/B2/B3 of the Post-Round 7 Technical Audit (`gpt-6.3-astra max`) PLUS the
Round 7 Panel breakthrough (`R6 305k v2` 4-skip dominating native 9.36um & overall Macro AUC):
- `8r6`:   PRIMARY — R6 (`305k v2` 4-skip) EMA warm-start, frozen backbone + frozen `dense_head`
           (`lr=2.5e-5`, 6 epochs), clean neighbor-safe curated+native data + direct differentiable
           recto BCE (`0.50`), within-tile stroke-vs-papyrus ranking (`0.25`), depth margin (`0.20`),
           and stronger surface supervision (`0.45`) so `8r6` builds its own R7-grade surface gate!
- `8r6_ft`: Controlled partial unfreeze (`unfreeze_blocks=2`, frozen `dense_head`, `lr=1.2e-5`, 4 ep)
           from `8r6` if further backbone adaptation is needed.
- `8a`:    R7 (`640k v3`) EMA warm-start, frozen backbone + frozen dense_head (`lr=1.0e-5`, 3 epochs),
           corrected neighbor-safe guards + UVGridMapping + Gaussian `ink_loss_weight`.
- `8b`:    Same as `8a` PLUS direct differentiable recto BCE (`0.50`), within-tile ranking (`0.25`),
           and positive depth-margin (`0.20`), 4 epochs.
- `8c`:    Same corrected data + direct recto objective warm-started from `R5` EMA (`lr=1.5e-5`, 4 ep).
- `8d`:    Controlled partial backbone unfreeze (`unfreeze_blocks=2`, optional `--unfreeze-dense-head`)
           from the winning `8a/8b/8c` checkpoint.
- Uses `QuotaEpochSampler` (exhaustion-before-repeat, scroll-family cap `<= 20%`, ~55% native share),
  FP32 masked loss reductions, atomic `latest.pt` + per-epoch EMA saving (`ema_epXX.pt`).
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

ROUND8_DOMAIN_WEIGHTS: dict[str, float] = {
    "native_9.36um_curated": 1.6,
    "native_8.64um_consensus": 1.8,
    "native_9.36um_consensus": 1.2,
    "native_7.91um_teacher": 1.0,
    "l2_curated": 2.6,
    "l2_curated_plus_ink3d": 1.8,
}

# Native-heavy domain mix (~71% native 7.91/8.64/9.36 um, 29% curated L2) for Route B final sprint (`8r6_ft`)
ROUND8_NATIVE_DOMAIN_WEIGHTS: dict[str, float] = {
    "native_8.64um_consensus": 2.8,
    "native_9.36um_curated": 2.0,
    "native_9.36um_consensus": 1.8,
    "native_7.91um_teacher": 1.2,
    "l2_curated": 2.0,
    "l2_curated_plus_ink3d": 1.2,
}

MODE_PRESETS: dict[str, dict[str, Any]] = {
    "8r6": {
        "epochs": 6,
        "lr": 2.5e-5,
        "unfreeze_blocks": 0,
        "unfreeze_dense_head": False,
        "max_uv_samples": 4096,
        "loss_kwargs": {
            "ink_bce_weight": 1.0,
            "ink_dice_weight": 0.75,
            "pos_weight": 1.35,
            "low_floor": 0.25,
            "high_ceil": 0.65,
            "mid_weight": 0.12,
            "tversky_alpha": 0.65,
            "tversky_beta": 0.35,
            "edge_grad_weight": 0.0,
            "offsheet_bleed_weight": 0.65,
            "air_neg_weight": 0.35,
            "surface_loss_weight": 0.45,
            "uv_proj_bce_weight": 0.50,
            "uv_local_rank_weight": 0.25,
            "uv_depth_margin_weight": 0.20,
            "uv_rank_margin": 0.50,
            "uv_depth_margin": 0.75,
        },
    },
    "8r6_ft": {
        "epochs": 5,
        "lr": 2.0e-5,
        "ema_decay": 0.990,
        "unfreeze_blocks": 2,
        "unfreeze_dense_head": False,
        "max_uv_samples": 4096,
        "domain_weights": ROUND8_NATIVE_DOMAIN_WEIGHTS,
        "loss_kwargs": {
            "ink_bce_weight": 1.0,
            "ink_dice_weight": 0.75,
            "pos_weight": 1.35,
            "low_floor": 0.25,
            "high_ceil": 0.65,
            "mid_weight": 0.12,
            "tversky_alpha": 0.65,
            "tversky_beta": 0.35,
            "edge_grad_weight": 0.25,
            "offsheet_bleed_weight": 0.70,
            "air_neg_weight": 0.35,
            "surface_loss_weight": 0.45,
            "uv_proj_bce_weight": 0.50,
            "uv_local_rank_weight": 0.25,
            "uv_depth_margin_weight": 0.20,
            "uv_rank_margin": 0.50,
            "uv_depth_margin": 0.75,
        },
    },
    "8a": {
        "epochs": 3,
        "lr": 1.0e-5,
        "unfreeze_blocks": 0,
        "unfreeze_dense_head": False,
        "max_uv_samples": 0,
        "loss_kwargs": {
            "ink_bce_weight": 1.0,
            "ink_dice_weight": 0.75,
            "pos_weight": 1.35,
            "low_floor": 0.25,
            "high_ceil": 0.65,
            "mid_weight": 0.12,
            "tversky_alpha": 0.65,
            "tversky_beta": 0.35,
            "edge_grad_weight": 0.0,
            "offsheet_bleed_weight": 0.65,
            "air_neg_weight": 0.35,
            "surface_loss_weight": 0.30,
        },
    },
    "8b": {
        "epochs": 4,
        "lr": 1.0e-5,
        "unfreeze_blocks": 0,
        "unfreeze_dense_head": False,
        "max_uv_samples": 4096,
        "loss_kwargs": {
            "ink_bce_weight": 1.0,
            "ink_dice_weight": 0.75,
            "pos_weight": 1.35,
            "low_floor": 0.25,
            "high_ceil": 0.65,
            "mid_weight": 0.12,
            "tversky_alpha": 0.65,
            "tversky_beta": 0.35,
            "edge_grad_weight": 0.0,
            "offsheet_bleed_weight": 0.65,
            "air_neg_weight": 0.35,
            "surface_loss_weight": 0.30,
            "uv_proj_bce_weight": 0.50,
            "uv_local_rank_weight": 0.25,
            "uv_depth_margin_weight": 0.20,
            "uv_rank_margin": 0.50,
            "uv_depth_margin": 0.75,
        },
    },
    "8c": {
        "epochs": 4,
        "lr": 1.5e-5,
        "unfreeze_blocks": 0,
        "unfreeze_dense_head": False,
        "max_uv_samples": 4096,
        "loss_kwargs": {
            "ink_bce_weight": 1.0,
            "ink_dice_weight": 0.75,
            "pos_weight": 1.35,
            "low_floor": 0.25,
            "high_ceil": 0.65,
            "mid_weight": 0.12,
            "tversky_alpha": 0.65,
            "tversky_beta": 0.35,
            "edge_grad_weight": 0.0,
            "offsheet_bleed_weight": 0.65,
            "air_neg_weight": 0.35,
            "surface_loss_weight": 0.30,
            "uv_proj_bce_weight": 0.50,
            "uv_local_rank_weight": 0.25,
            "uv_depth_margin_weight": 0.20,
            "uv_rank_margin": 0.50,
            "uv_depth_margin": 0.75,
        },
    },
    "8d": {
        "epochs": 5,
        "lr": 1.5e-5,
        "unfreeze_blocks": 2,
        "unfreeze_dense_head": True,
        "max_uv_samples": 4096,
        "loss_kwargs": {
            "ink_bce_weight": 1.0,
            "ink_dice_weight": 0.75,
            "pos_weight": 1.35,
            "low_floor": 0.25,
            "high_ceil": 0.65,
            "mid_weight": 0.12,
            "tversky_alpha": 0.65,
            "tversky_beta": 0.35,
            "edge_grad_weight": 0.0,
            "offsheet_bleed_weight": 0.65,
            "air_neg_weight": 0.35,
            "surface_loss_weight": 0.30,
            "uv_proj_bce_weight": 0.50,
            "uv_local_rank_weight": 0.25,
            "uv_depth_margin_weight": 0.20,
            "uv_rank_margin": 0.50,
            "uv_depth_margin": 0.75,
        },
    },
}


def _safe_copy(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    except OSError as exc:
        print(f"[backup warning] failed to copy {src.name} -> {dst}: {exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 8 Controlled Correction & Direct-Recto Supervision Pipeline")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--mode", choices=("8r6", "8r6_ft", "8a", "8b", "8c", "8d"), default="8r6")
    ap.add_argument("--warm-start", type=Path, required=True, help="EMA checkpoint to warm-start from (R6, R7, or R5)")
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--scale-budget", type=float, default=1.0)
    ap.add_argument("--build-workers", type=int, default=10)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument("--unfreeze-blocks", type=int, default=None)
    ap.add_argument("--unfreeze-dense-head", action="store_true", default=None)
    ap.add_argument("--freeze-dense-head", action="store_true")
    ap.add_argument("--max-scroll-share", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=809)
    ap.add_argument("--val-scrolls", nargs="*", default=["PHerc0009B", "PHerc0814", "PHerc0306B"])
    ap.add_argument("--backup-dir", type=Path, default=None)
    args = ap.parse_args()

    preset = MODE_PRESETS[args.mode]
    epochs = int(args.epochs if args.epochs is not None else preset["epochs"])
    lr = float(args.lr if args.lr is not None else preset["lr"])
    ema_decay = float(args.ema_decay if args.ema_decay is not None else preset.get("ema_decay", 0.996))
    unfreeze_blocks = int(args.unfreeze_blocks if args.unfreeze_blocks is not None else preset["unfreeze_blocks"])
    if args.freeze_dense_head:
        unfreeze_dh = False
    elif args.unfreeze_dense_head:
        unfreeze_dh = True
    else:
        unfreeze_dh = bool(preset["unfreeze_dense_head"])

    work = args.work_dir.resolve()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available() and vram_gb < 20.0:
        raise RuntimeError(f"Refusing to run Round 8 192^3 on low-VRAM GPU ({vram_gb:.1f} GB < 20 GB).")

    # Detect backbone family from warm-start checkpoint for clean directory naming and batch sizing
    bb_tag = "dinovol640k"
    is_305k = args.mode.startswith("8r6")
    if args.warm_start.exists():
        _meta = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        _mcfg = _meta.get("model_config", {})
        _dvcfg = _mcfg.get("dinovol_model_config", {}) if isinstance(_mcfg, dict) else {}
        _emb = int(_dvcfg.get("embed_dim", _mcfg.get("embed_dim", 480)))
        is_305k = _emb <= 320
        bb_tag = "dinovol305k" if is_305k else "dinovol640k"
        del _meta
    bs, ga = (2, 4) if (vram_gb >= (38.0 if is_305k else 60.0)) else (1, 8)

    catalog_path = work / "manifests" / "curated_native_v7_catalog.json"
    shards_dir = args.shards_dir or (work / "data" / f"shards_v8_clean_c{args.crop_size}")
    ledger_path = args.ledger or (work / "manifests" / f"training_regions_v8_c{args.crop_size}.json")
    ckpt_dir = work / "checkpoints" / f"{bb_tag}_r8_{args.mode}_c{args.crop_size}"

    print(
        f"=== ROUND 8 [{args.mode.upper()} | {bb_tag}] | crop={args.crop_size}^3 | bs={bs}x{ga} | epochs={epochs} | "
        f"lr={lr:.2e} | unfreeze_blocks={unfreeze_blocks} | unfreeze_dense_head={unfreeze_dh} ===",
        flush=True,
    )
    print(f"Loss kwargs: {json.dumps(preset['loss_kwargs'])}", flush=True)

    t0 = time.time()
    if not args.skip_build:
        sys.path.insert(0, str(work / "scripts"))
        from build_round8_dataset import build_round8_dataset

        build_round8_dataset(
            catalog_path=catalog_path,
            out_dir=shards_dir,
            ledger_path=ledger_path,
            crop_size=args.crop_size,
            scale_budget=args.scale_budget,
            workers=args.build_workers,
            seed=808,
            max_uv_samples=4096,
        )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"Compliance verified: {count} Round 8 cubes, 0 violations.", flush=True)
    if args.backup_dir is not None:
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)

    local_latest = ckpt_dir / "latest.pt"
    resume_from = local_latest if local_latest.exists() else args.warm_start
    reset_opt = not local_latest.exists()

    best_pt = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_dir,
        ledger_path=ledger_path,
        val_scrolls=args.val_scrolls,
        arch="dinovol",
        freeze_backbone=True,
        unfreeze_last_blocks=unfreeze_blocks,
        unfreeze_dense_head=unfreeze_dh,
        backbone_lr_mult=0.06 if is_305k else 0.08,
        dense_head_lr_mult=0.25,
        crop_size=args.crop_size,
        grad_checkpoint=True,
        resume_path=resume_from,
        reset_optimizer=reset_opt,
        epochs=epochs,
        batch_size=bs,
        grad_accum=ga,
        lr=lr,
        weight_decay=1e-3,
        ema_decay=ema_decay,
        num_workers=2,
        seed=args.seed,
        use_amp=True,
        domain_weights=preset.get("domain_weights", ROUND8_DOMAIN_WEIGHTS),
        max_scroll_share=args.max_scroll_share,
        max_uv_samples=int(preset["max_uv_samples"]),
        save_every_epoch_ema=True,
        loss_kwargs=preset["loss_kwargs"],
    )

    if args.backup_dir is not None:
        _safe_copy(best_pt, args.backup_dir / f"round8_{args.mode}_best.pt")
        _safe_copy(ckpt_dir / "best_sharp.pt", args.backup_dir / f"round8_{args.mode}_sharp.pt")
        _safe_copy(ckpt_dir / "latest.pt", args.backup_dir / f"round8_{args.mode}_latest.pt")
        _safe_copy(ckpt_dir / "train_history.json", args.backup_dir / f"round8_{args.mode}_history.json")
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)
        for ep_ckpt in sorted(ckpt_dir.glob("ema_ep*.pt")):
            _safe_copy(ep_ckpt, args.backup_dir / f"epoch_emas_{args.mode}" / ep_ckpt.name)
        print(f"Backed up Round 8 [{args.mode}] checkpoints & epoch EMAs -> {args.backup_dir}", flush=True)

    print(f"\n=== Round 8 [{args.mode.upper()}] COMPLETE in {(time.time() - t0) / 3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
