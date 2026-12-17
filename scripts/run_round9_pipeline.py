"""Round 9 Root-Cause Generalist Training Pipeline (`R6 EMA` Mainline + All 6 P0 Fixes).

Modes:
- `9a_frozen`:  Stage 1 — R6 EMA warm-start, frozen backbone + frozen dense_head, ALL 6 P0 fixes
                (reference-normalized `source_weight`, strict 18% scroll-family cap, fail-closed
                M7 off-sheet gating, split natural UV BCE + stratified UV Rank, continuous reader
                confidence, probability-space unbiased smooth-max, L2-SP anchor).
- `9b_physics`: PRIMARY MAINLINE — `9a_frozen` PLUS crop-local 3D synchrotron physics domain
                randomization (`CT3DPhysicsAugConfig`: anisotropic 3D PSF, 3D low-freq illumination
                field, pre-norm Gamma, mild gain/bias/noise, >= 25% clean samples).
- `9d_vit1`:    Stage 4 controlled unfreeze — ONLY last 1 ViT block (`unfreeze_vit_blocks=1,
                unfreeze_cnn_stages=0, unfreeze_norm=False, freeze_dense_head=True`, `lr_bb=2.5e-7`,
                L2-SP `vit=2.0`) warm-started from best frozen `9b_physics`/`9c`.
- `9e_640k`:    Stage 5 controlled 640k branch repair — adds `decoder_aux_weight=0.15` and
                `decoder_blank_weight=0.05` (`return_diagnostics=True`, optional `--reset-ink-readout`)
                to resolve `decoder + shortcut` shift unidentifiability.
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

from ink3d.augment_ct3d import CT3DPhysicsAugConfig
from ink3d.compliance import audit_ledger_file
from ink3d.losses import DEFAULT_ROUND9_LABEL_KIND_CONFIG
from ink3d.train import train_model

# Pre-ATLAS domain quotas matching GPT Section 5.3 (100% sum; strictly bounded by 18% family cap!)
ROUND9_DOMAIN_WEIGHTS: dict[str, float] = {
    "l2_curated": 0.42,
    "l2_curated_plus_ink3d": 0.42,  # fallback alias if catalog tags Paris4 as l2_curated_plus_ink3d
    "native_9.36um_curated": 0.13,
    "native_8.64um_consensus": 0.18,
    "native_9.36um_consensus": 0.15,
    "native_7.91um_teacher": 0.12,
}

# Post-ATLAS domain quotas matching GPT Section 5.3 (70% diverse native across 10+ scroll families!)
ROUND9_ATLAS_DOMAIN_WEIGHTS: dict[str, float] = {
    "l2_curated": 0.30,
    "l2_curated_plus_ink3d": 0.30,
    "native_9.36um_curated": 0.12,
    "native_8.64um_consensus": 0.12,
    "native_9.36um_consensus": 0.12,
    "atlas_8.64um": 0.16,
    "atlas_9.36um": 0.12,
    "native_7.91um_teacher": 0.06,
}

# Expected planned source_weight per domain (used to compute exact fixed `source_weight_ref`!)
DOMAIN_DEFAULT_SOURCE_WEIGHT: dict[str, float] = {
    "l2_curated": 0.90,
    "l2_curated_plus_ink3d": 0.90,
    "native_9.36um_curated": 1.00,
    "native_8.64um_consensus": 0.80,
    "native_9.36um_consensus": 0.80,
    "atlas_8.64um": 0.60,
    "atlas_9.36um": 0.60,
    "native_7.91um_teacher": 0.50,
}

ROUND9_BASE_LOSS_KWARGS: dict[str, Any] = {
    "ink_bce_weight": 1.0,
    "ink_dice_weight": 0.75,
    "pos_weight": 1.25,
    "focal_gamma": 1.0,
    "tversky_alpha": 0.60,
    "tversky_beta": 0.40,
    "edge_grad_weight": 0.10,
    "calibrate_targets": True,
    "low_floor": 0.25,
    "high_ceil": 0.65,
    "use_continuous_confidence": True,
    "conf_min": 0.30,
    "conf_power": 1.5,
    "conf_disagree_sigma": 0.22,
    "use_label_kind_overrides": True,
    "label_kind_config": DEFAULT_ROUND9_LABEL_KIND_CONFIG,
    "offsheet_bleed_weight": 0.55,
    "air_neg_weight": 0.30,
    "surface_loss_weight": 0.40,
    "uv_proj_bce_weight": 0.40,
    "uv_local_rank_weight": 0.20,
    "uv_depth_margin_weight": 0.12,
    "uv_rank_margin": 0.35,
    "uv_depth_margin": 0.50,
    "uv_proj_mode": "prob_smoothmax",
    "uv_prob_tau": 0.08,
    "uv_bce_pos_weight": 1.0,
    "require_valid_m7_for_offsheet": True,
}

MODE_PRESETS: dict[str, dict[str, Any]] = {
    "9a_frozen": {
        "epochs": 4,
        "lr": 1.5e-5,
        "ema_decay": 0.992,
        "unfreeze_vit_blocks": 0,
        "unfreeze_cnn_stages": 0,
        "unfreeze_norm": False,
        "unfreeze_dense_head": False,
        "backbone_lr_mult": 0.05,
        "physics_aug": False,
        "return_diagnostics": False,
        "l2sp_lambdas": {"decoder": 0.30, "local_stem": 0.50},
        "loss_overrides": {},
    },
    "9b_physics": {
        "epochs": 5,
        "lr": 1.5e-5,
        "ema_decay": 0.992,
        "unfreeze_vit_blocks": 0,
        "unfreeze_cnn_stages": 0,
        "unfreeze_norm": False,
        "unfreeze_dense_head": False,
        "backbone_lr_mult": 0.05,
        "physics_aug": True,
        "return_diagnostics": False,
        "l2sp_lambdas": {"decoder": 0.30, "local_stem": 0.50},
        "loss_overrides": {},
    },
    "9c_atlas": {
        "epochs": 4,
        "lr": 1.5e-5,
        "ema_decay": 0.992,
        "unfreeze_vit_blocks": 0,
        "unfreeze_cnn_stages": 0,
        "unfreeze_norm": False,
        "unfreeze_dense_head": False,
        "backbone_lr_mult": 0.05,
        "physics_aug": True,
        "return_diagnostics": False,
        "l2sp_lambdas": {"decoder": 0.30, "local_stem": 0.50},
        "loss_overrides": {},
    },
    "9d_vit1": {
        "epochs": 2,
        "lr": 1.0e-5,
        "ema_decay": 0.990,
        "unfreeze_vit_blocks": 1,
        "unfreeze_cnn_stages": 0,
        "unfreeze_norm": False,
        "unfreeze_dense_head": False,
        "backbone_lr_mult": 0.025,  # 2.5e-7 ViT LR!
        "physics_aug": True,
        "return_diagnostics": False,
        "l2sp_lambdas": {"decoder": 0.30, "local_stem": 0.50, "vit": 2.00},
        "loss_overrides": {},
    },
    "9e_640k": {
        "epochs": 3,
        "lr": 1.0e-5,
        "ema_decay": 0.992,
        "unfreeze_vit_blocks": 0,
        "unfreeze_cnn_stages": 0,
        "unfreeze_norm": False,
        "unfreeze_dense_head": False,
        "backbone_lr_mult": 0.05,
        "physics_aug": True,
        "return_diagnostics": True,
        "l2sp_lambdas": {"decoder": 0.25, "local_stem": 0.40},
        "loss_overrides": {
            "decoder_aux_weight": 0.15,
            "decoder_blank_weight": 0.05,
        },
    },
}


def compute_source_weight_ref(
    ledger_path: Path,
    domain_weights: dict[str, float],
    exclude_scrolls: set[str] | None = None,
) -> float:
    """Compute exact fixed reference weight `w_ref` from active training domains."""
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    by_dom: dict[str, list[float]] = {}
    for r in raw.get("regions", []):
        if r.get("split") == "val" or str(r.get("domain", "")).startswith("val_"):
            continue
        if exclude_scrolls and str(r.get("scroll_id", "")) in exclude_scrolls:
            continue
        dom = str(r.get("domain", ""))
        sw = float(r.get("source_weight", DOMAIN_DEFAULT_SOURCE_WEIGHT.get(dom, 0.85)))
        by_dom.setdefault(dom, []).append(sw)
    if not by_dom:
        return 0.85
    w_sum = 0.0
    sw_weighted = 0.0
    for dom, sws in by_dom.items():
        dw = float(domain_weights.get(dom, 0.10))
        w_sum += dw
        sw_weighted += dw * (sum(sws) / float(len(sws)))
    return round(sw_weighted / max(w_sum, 1e-6), 4)


def _safe_copy(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    except OSError as exc:
        print(f"[backup warning] failed to copy {src.name} -> {dst}: {exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 9 Root-Cause Generalist Training Pipeline")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--mode", choices=("9a_frozen", "9b_physics", "9c_atlas", "9d_vit1", "9e_640k"), default="9b_physics")
    ap.add_argument("--warm-start", type=Path, required=True, help="EMA checkpoint to warm-start from (R6 EMA)")
    ap.add_argument("--l2sp-anchor", type=Path, default=None, help="Fixed anchor checkpoint for L2-SP (defaults to --warm-start)")
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--val-manifest", type=Path, default=None)
    ap.add_argument("--scale-budget", type=float, default=1.0)
    ap.add_argument("--build-workers", type=int, default=10)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument("--max-scroll-share", type=float, default=0.18)
    ap.add_argument("--max-repeats-per-cube", type=int, default=2)
    ap.add_argument("--max-optimizer-steps", type=int, default=None)
    ap.add_argument("--reset-ink-readout", action="store_true")
    ap.add_argument("--no-l2sp", action="store_true")
    ap.add_argument("--l2sp-decoder", type=float, default=None, help="Override L2-SP lambda for decoder group")
    ap.add_argument("--l2sp-local-stem", type=float, default=None, help="Override L2-SP lambda for local_stem group")
    ap.add_argument("--uv-weight-scale", type=float, default=1.0, help="Multiplier on UV BCE/rank/depth loss weights (0.0 disables UV losses)")
    ap.add_argument("--exclude-train-scrolls", nargs="*", default=None, help="Optional train scroll IDs to exclude (e.g. PHerc0343P)")
    ap.add_argument("--run-tag", type=str, default=None, help="Optional suffix for isolated checkpoint/backup naming")
    ap.add_argument("--seed", type=int, default=901)
    ap.add_argument("--val-scrolls", nargs="*", default=["PHerc0009B", "PHerc0814", "PHerc0306B"])
    ap.add_argument("--backup-dir", type=Path, default=None)
    args = ap.parse_args()

    preset = MODE_PRESETS[args.mode]
    epochs = int(args.epochs if args.epochs is not None else preset["epochs"])
    lr = float(args.lr if args.lr is not None else preset["lr"])
    ema_decay = float(args.ema_decay if args.ema_decay is not None else preset["ema_decay"])

    work = args.work_dir.resolve()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available() and vram_gb < 20.0:
        raise RuntimeError(f"Refusing to run Round 9 192^3 on low-VRAM GPU ({vram_gb:.1f} GB < 20 GB).")

    bb_tag = "dinovol305k"
    is_305k = True
    if args.warm_start.exists():
        _meta = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        _mcfg = _meta.get("model_config", {})
        _dvcfg = _mcfg.get("dinovol_model_config", {}) if isinstance(_mcfg, dict) else {}
        _emb = int(_dvcfg.get("embed_dim", _mcfg.get("embed_dim", 288)))
        is_305k = _emb <= 320
        bb_tag = "dinovol305k" if is_305k else "dinovol640k"
        del _meta
    bs, ga = (2, 4) if (vram_gb >= (38.0 if is_305k else 60.0)) else (1, 8)

    catalog_path = work / "manifests" / "curated_native_v7_catalog.json"
    shards_dir = args.shards_dir or (work / "data" / f"shards_v9_clean_c{args.crop_size}")
    ledger_path = args.ledger or (work / "manifests" / f"training_regions_v9_c{args.crop_size}.json")
    val_manifest_path = args.val_manifest or (ledger_path.parent / f"val_cube_ids_v9_c{args.crop_size}.json")
    run_name = f"{args.mode}_{args.run_tag}" if args.run_tag else args.mode
    ckpt_dir = work / "checkpoints" / f"{bb_tag}_r9_{run_name}_c{args.crop_size}"

    t0 = time.time()
    if not args.skip_build:
        sys.path.insert(0, str(work / "scripts"))
        from build_round9_dataset import build_round9_dataset

        build_round9_dataset(
            catalog_path=catalog_path,
            out_dir=shards_dir,
            ledger_path=ledger_path,
            val_manifest_path=val_manifest_path,
            crop_size=args.crop_size,
            scale_budget=args.scale_budget,
            workers=args.build_workers,
            train_seed=901,
            val_seed=9901,
            uv_bce_samples=2048,
            uv_rank_samples=2048,
        )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"Compliance verified: {count} Round 9 cubes, 0 violations.", flush=True)
    if args.backup_dir is not None:
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)
        _safe_copy(val_manifest_path, args.backup_dir / val_manifest_path.name)

    val_cube_ids: list[str] | None = None
    if val_manifest_path.exists():
        vm_raw = json.loads(val_manifest_path.read_text(encoding="utf-8"))
        val_cube_ids = list(vm_raw.get("val_cube_ids", []))
        print(f"Loaded fixed deterministic validation set ({len(val_cube_ids)} cubes) from {val_manifest_path}", flush=True)

    # Resolve domain weights strictly matching active non-excluded domains present in the ledger
    excl_set = set(args.exclude_train_scrolls or [])
    ledger_raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    train_doms = {
        str(r.get("domain", ""))
        for r in ledger_raw.get("regions", [])
        if r.get("split") != "val"
        and not str(r.get("domain", "")).startswith("val_")
        and str(r.get("scroll_id", "")) not in excl_set
    }
    has_atlas = ("atlas_8.64um" in train_doms) or ("atlas_9.36um" in train_doms)
    base_dw = ROUND9_ATLAS_DOMAIN_WEIGHTS if has_atlas else ROUND9_DOMAIN_WEIGHTS
    l2_target = float(base_dw["l2_curated"])
    active_dw: dict[str, float] = {}
    # Split L2 target proportionally across l2_curated & l2_curated_plus_ink3d if both exist
    l2_doms = [d for d in ("l2_curated", "l2_curated_plus_ink3d") if d in train_doms]
    if len(l2_doms) == 2:
        l2_counts = {
            d: sum(
                1 for r in ledger_raw.get("regions", [])
                if r.get("domain") == d and r.get("split") != "val" and str(r.get("scroll_id", "")) not in excl_set
            )
            for d in l2_doms
        }
        tot_l2 = max(1, sum(l2_counts.values()))
        for d in l2_doms:
            active_dw[d] = round(l2_target * l2_counts[d] / float(tot_l2), 4)
    elif len(l2_doms) == 1:
        active_dw[l2_doms[0]] = l2_target
    for d in (
        "native_9.36um_curated", "native_8.64um_consensus", "native_9.36um_consensus",
        "atlas_8.64um", "atlas_9.36um", "native_7.91um_teacher",
    ):
        if d in train_doms and d in base_dw:
            active_dw[d] = base_dw[d]

    w_ref = compute_source_weight_ref(ledger_path, active_dw, exclude_scrolls=excl_set)
    loss_kwargs = dict(ROUND9_BASE_LOSS_KWARGS)
    loss_kwargs.update(preset.get("loss_overrides", {}))
    loss_kwargs["source_weight_ref"] = w_ref
    uv_scale = float(args.uv_weight_scale)
    if uv_scale != 1.0:
        for k in ("uv_proj_bce_weight", "uv_local_rank_weight", "uv_depth_margin_weight"):
            loss_kwargs[k] = float(loss_kwargs[k]) * uv_scale

    phys_cfg = CT3DPhysicsAugConfig(enabled=True) if preset["physics_aug"] else None
    l2sp_lambdas = None if args.no_l2sp else dict(preset.get("l2sp_lambdas") or {})
    if l2sp_lambdas is not None:
        if args.l2sp_decoder is not None:
            l2sp_lambdas["decoder"] = float(args.l2sp_decoder)
        if args.l2sp_local_stem is not None:
            l2sp_lambdas["local_stem"] = float(args.l2sp_local_stem)
    anchor_ckpt = args.l2sp_anchor or args.warm_start

    print(
        f"=== ROUND 9 [{args.mode.upper()} | {bb_tag}] | crop={args.crop_size}^3 | bs={bs}x{ga} | "
        f"epochs={epochs} | lr={lr:.2e} | ema={ema_decay} | w_ref={w_ref:.4f} | "
        f"vit={preset['unfreeze_vit_blocks']} cnn={preset['unfreeze_cnn_stages']} | "
        f"physics_aug={preset['physics_aug']} | l2sp={l2sp_lambdas} ===",
        flush=True,
    )
    print(f"Active domain quotas: {active_dw} | family_cap={args.max_scroll_share:.0%}", flush=True)

    local_latest = ckpt_dir / "latest.pt"
    resume_from = local_latest if local_latest.exists() else args.warm_start
    reset_opt = not local_latest.exists()

    best_pt = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_dir,
        ledger_path=ledger_path,
        val_scrolls=args.val_scrolls,
        val_cube_ids=val_cube_ids,
        exclude_train_scrolls=args.exclude_train_scrolls,
        arch="dinovol",
        freeze_backbone=True,
        unfreeze_vit_blocks=int(preset["unfreeze_vit_blocks"]),
        unfreeze_cnn_stages=int(preset["unfreeze_cnn_stages"]),
        unfreeze_norm=bool(preset["unfreeze_norm"]),
        unfreeze_dense_head=bool(preset["unfreeze_dense_head"]),
        backbone_lr_mult=float(preset["backbone_lr_mult"]),
        dense_head_lr_mult=0.25,
        reset_ink_readout=bool(args.reset_ink_readout),
        return_diagnostics=bool(preset["return_diagnostics"]),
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
        domain_weights=active_dw,
        max_scroll_share=args.max_scroll_share,
        strict_scroll_cap=True,
        max_repeats_per_cube=args.max_repeats_per_cube,
        max_uv_bce_samples=2048,
        max_uv_rank_samples=2048,
        physics_aug_cfg=phys_cfg,
        strict_m7_flag=True,
        l2sp_lambdas=l2sp_lambdas,
        l2sp_anchor_path=anchor_ckpt,
        max_optimizer_steps=args.max_optimizer_steps,
        save_every_epoch_ema=True,
        loss_kwargs=loss_kwargs,
    )

    if args.backup_dir is not None:
        _safe_copy(best_pt, args.backup_dir / f"round9_{run_name}_best.pt")
        _safe_copy(ckpt_dir / "best_sharp.pt", args.backup_dir / f"round9_{run_name}_sharp.pt")
        _safe_copy(ckpt_dir / "latest.pt", args.backup_dir / f"round9_{run_name}_latest.pt")
        _safe_copy(ckpt_dir / "train_history.json", args.backup_dir / f"round9_{run_name}_history.json")
        _safe_copy(ckpt_dir / "train_config_snapshot.json", args.backup_dir / f"round9_{run_name}_config.json")
        _safe_copy(ledger_path, args.backup_dir / ledger_path.name)
        _safe_copy(val_manifest_path, args.backup_dir / val_manifest_path.name)
        for ep_ckpt in sorted(ckpt_dir.glob("ema_ep*.pt")):
            _safe_copy(ep_ckpt, args.backup_dir / f"epoch_emas_{run_name}" / ep_ckpt.name)
        print(f"Backed up Round 9 [{run_name}] checkpoints & epoch EMAs -> {args.backup_dir}", flush=True)

    print(f"\n=== Round 9 [{args.mode.upper()}] COMPLETE in {(time.time() - t0) / 3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
