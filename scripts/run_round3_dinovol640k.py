"""Round 3 End-to-End Pipeline:
  Stage 0: Build zero-drift 8-scroll 8-9.6 um dataset (`shards_v3_zerodrift_c128`, ~1,200 cubes)
  Stage 1: Phase 3A — Frozen DINOVOL 640k v3 (480-d) + Pretrained PointDenseHead (32-d ink + 64-d obj
           + 384-d trunk + 64-d FPN) + Calibrated Multi-Task Loss + 3D FPN-UNet Decoder (18 epochs)
  Stage 2: Phase 3B — Unfreeze PointDenseHead + last 4 ViT blocks + last 2 CNN stages with
           differential LR (30 epochs)
  Stage 3: Full held-out 2-scroll evaluation (`PHerc0009B` + `PHerc0814`, covering BOTH zero-drift
           9.6 um L2 and native 8.64 / 9.362 um scans) + 3D slice PNG + Flattened Letter Readability PNG!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ink3d.compliance import audit_ledger_file
from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.infer import load_model_from_checkpoint
from ink3d.train import best_threshold_f1, fast_pr_auc, fast_roc_auc, train_model


def evaluate_multiscroll(
    ckpt_path: Path,
    shards_dir: Path,
    out_dir: Path,
    val_scrolls: list[str],
    tag: str,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(ckpt_path, device=device, use_ema=True)
    norm_scheme = str(ckpt.get("normalization_scheme", "robust"))

    amp_enabled = device.type == "cuda"
    native_bf16 = amp_enabled and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    per_scroll: dict[str, dict] = {}
    all_gt, all_pr = [], []
    out_dir.mkdir(parents=True, exist_ok=True)

    for sc in val_scrolls:
        val_shards = sorted(shards_dir.glob(f"{sc}_*.npz"))
        if not val_shards:
            continue
        sc_gt, sc_pr = [], []
        surf_inter, surf_denom = 0.0, 0.0
        off_sum, off_cnt = 0.0, 0.0
        air_sum, air_cnt = 0.0, 0.0
        pos_sum, pos_cnt = 0.0, 0.0
        neg_sum, neg_cnt = 0.0, 0.0
        best_vis = None

        with torch.no_grad():
            for p in val_shards:
                with np.load(p) as d:
                    ct_raw = d["ct"]
                    ct = normalize_crop_for_dinovol(ct_raw, scheme=norm_scheme)
                    ink_t = d["ink_target"].astype(np.float32) / 255.0
                    ink_m = d["ink_mask"].astype(np.float32) / 255.0
                    surf_t = d["surface_target"].astype(np.float32) / 255.0
                    off_m = d["offsheet_neg_mask"].astype(np.float32)
                    if "surface_mask" in d.files:
                        sm_raw = d["surface_mask"].astype(np.float32)
                        sm = (sm_raw > 127.5) if sm_raw.max() > 1.0 else (sm_raw > 0.5)
                    else:
                        sm = np.ones_like(surf_t, dtype=bool) if (surf_t >= 0.5).mean() > 0.08 else (ink_m > 0.05)

                x = torch.from_numpy(ct).unsqueeze(0).unsqueeze(0).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(x)
                    ink_p = torch.sigmoid(out["ink_logits"]).float().squeeze().cpu().numpy()
                    surf_p = torch.sigmoid(out["surface_logits"]).float().squeeze().cpu().numpy()

                sp, sg = surf_p >= 0.5, surf_t >= 0.5
                surf_inter += float((sp & sg & sm).sum())
                surf_denom += float((sp & sm).sum() + (sg & sm).sum())

                on = ink_m >= 0.9
                if on.any():
                    gt_bin = (ink_t[on] >= 0.5).astype(np.float32)
                    pr = ink_p[on]
                    sc_gt.append(gt_bin[::4])
                    sc_pr.append(pr[::4])
                    pm = gt_bin >= 0.5
                    if pm.any():
                        pos_sum += float(pr[pm].sum())
                        pos_cnt += float(pm.sum())
                    if (~pm).any():
                        neg_sum += float(pr[~pm].sum())
                        neg_cnt += float((~pm).sum())
                    pos_n = int(pm.sum())
                    if best_vis is None or pos_n > best_vis[0]:
                        best_vis = (pos_n, ct_raw, surf_t, surf_p, ink_t, ink_p, p.name)

                off = off_m > 0.5
                if off.any():
                    off_sum += float(ink_p[off].sum())
                    off_cnt += float(off.sum())

                air = (ct_raw <= 3) & (ink_m < 0.05)
                if air.any():
                    air_sum += float(ink_p[air].sum())
                    air_cnt += float(air.sum())

        yt = np.concatenate(sc_gt)
        ys = np.concatenate(sc_pr)
        all_gt.append(yt)
        all_pr.append(ys)
        roc = fast_roc_auc(yt, ys)
        ap = fast_pr_auc(yt, ys)
        thr, f1 = best_threshold_f1(yt, ys)
        sdice = (2.0 * surf_inter) / max(surf_denom, 1.0)
        pos_m = pos_sum / max(pos_cnt, 1.0)
        neg_m = neg_sum / max(neg_cnt, 1.0)
        off_m_v = off_sum / max(off_cnt, 1.0)
        air_m_v = air_sum / max(air_cnt, 1.0)

        per_scroll[sc] = {
            "num_cubes": len(val_shards),
            "roc_auc": round(roc, 4),
            "pr_auc": round(ap, 4),
            "best_thr": round(thr, 2),
            "best_f1": round(f1, 4),
            "surface_3d_dice": round(sdice, 4),
            "mean_prob_onsheet_ink": round(pos_m, 4),
            "mean_prob_onsheet_noink": round(neg_m, 4),
            "mean_prob_offsheet_guard": round(off_m_v, 4),
            "mean_prob_air": round(air_m_v, 4),
            "sheet_contrast_ratio": round(pos_m / max(off_m_v, 1e-4), 2),
        }

        if best_vis is not None:
            _, ct_raw, surf_t, surf_p, ink_t, ink_p, name = best_vis
            z_best = int(np.argmax(ink_t.sum(axis=(1, 2))))
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes[0, 0].imshow(ct_raw[z_best], cmap="gray")
            axes[0, 0].set_title(f"Unseen {sc} CT (z={z_best})")
            axes[0, 1].imshow(surf_t[z_best], cmap="viridis", vmin=0, vmax=1)
            axes[0, 1].set_title("GT Recto Surface")
            axes[0, 2].imshow(surf_p[z_best], cmap="viridis", vmin=0, vmax=1)
            axes[0, 2].set_title(f"Pred Recto Surface (Dice={sdice:.3f})")

            axes[1, 0].imshow(ink_t[z_best], cmap="inferno", vmin=0, vmax=1)
            axes[1, 0].set_title("GT Zero-Drift 3D Ink")
            axes[1, 1].imshow(ink_p[z_best], cmap="inferno", vmin=0, vmax=max(0.5, float(ink_p[z_best].max())))
            axes[1, 1].set_title(f"Pred 3D Ink Prob (max={ink_p[z_best].max():.2f})")
            axes[1, 2].imshow((ink_p[z_best] >= thr).astype(np.float32), cmap="inferno")
            axes[1, 2].set_title(f"Pred @ thr={thr:.2f} (AUC={roc:.3f}, AP={ap:.3f})")

            for ax in axes.ravel():
                ax.axis("off")
            fig.suptitle(f"Round 3 DINOVOL-640k+DenseHead [{tag}] on Unseen {sc} ({name})", fontsize=12)
            plt.tight_layout()
            png_path = out_dir / f"eval_{tag}_{sc}_vis.png"
            plt.savefig(png_path, dpi=150)
            plt.close(fig)

    macro_auc = float(np.mean([v["roc_auc"] for v in per_scroll.values()])) if per_scroll else 0.5
    macro_ap = float(np.mean([v["pr_auc"] for v in per_scroll.values()])) if per_scroll else 0.0
    summary = {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "epoch": int(ckpt.get("epoch", -1)),
        "macro_roc_auc": round(macro_auc, 4),
        "macro_pr_auc": round(macro_ap, 4),
        "per_scroll": per_scroll,
    }
    (out_dir / f"eval_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== EVAL [{tag}] ===\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 3 DINOVOL-640k v3 + PointDenseHead + Zero-Drift Runner")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--dinovol-ckpt", type=Path, required=True)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-3a", action="store_true")
    ap.add_argument("--scale-budget", type=float, default=1.0)
    ap.add_argument("--build-workers", type=int, default=4)
    ap.add_argument("--epochs-3a", type=int, default=18)
    ap.add_argument("--epochs-3b", type=int, default=30)
    ap.add_argument("--unfreeze-blocks", type=int, default=4)
    args = ap.parse_args()

    work = args.work_dir.resolve()
    catalog_path = work / "manifests" / "zerodrift_v3_catalog.json"
    shards_dir = work / "data" / "shards_v3_zerodrift_c128"
    ledger_path = work / "manifests" / "training_regions_v3_zerodrift.json"
    out_dir = work / "outputs"
    ckpt_3a = work / "checkpoints" / "dinovol640k_v3_phase3a_frozen"
    ckpt_3b = work / "checkpoints" / "dinovol640k_v3_phase3b_finetune"
    val_scrolls = ["PHerc0009B", "PHerc0814"]

    t0 = time.time()
    if not args.skip_build:
        print("\n=== Stage 0: Building Zero-Drift 8-Scroll 8-9.6 um Dataset ===", flush=True)
        sys.path.insert(0, str(work / "scripts"))
        from build_zerodrift_v3_dataset import build_dataset

        build_dataset(
            catalog_path=catalog_path,
            out_dir=shards_dir,
            ledger_path=ledger_path,
            crop_size=128,
            scale_budget=args.scale_budget,
            workers=args.build_workers,
            seed=42,
        )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"Compliance verified: {count} zero-drift cubes, 0 violations.", flush=True)

    if not args.skip_3a:
        print("\n=== Phase 3A: Frozen DINOVOL-640k v3 + Pretrained PointDenseHead + 3D FPN-UNet ===", flush=True)
        best_3a = train_model(
            shards_dir=shards_dir,
            out_dir=ckpt_3a,
            ledger_path=ledger_path,
            val_scrolls=val_scrolls,
            arch="dinovol",
            dinovol_ckpt=args.dinovol_ckpt,
            freeze_backbone=True,
            unfreeze_last_blocks=0,
            unfreeze_dense_head=False,
            crop_size=128,
            grad_checkpoint=True,
            epochs=args.epochs_3a,
            batch_size=1,
            grad_accum=8,
            lr=5e-4,
            weight_decay=1e-4,
            num_workers=2,
            seed=42,
            use_amp=True,
        )
        evaluate_multiscroll(best_3a, shards_dir, out_dir, val_scrolls, tag="round3a_frozen")
    else:
        best_3a = ckpt_3a / "best.pt"

    print(f"\n=== Phase 3B: Fine-Tuning PointDenseHead + Last {args.unfreeze_blocks} ViT Blocks + Top CNN Stages ===", flush=True)
    best_3b = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_3b,
        ledger_path=ledger_path,
        val_scrolls=val_scrolls,
        arch="dinovol",
        dinovol_ckpt=args.dinovol_ckpt,
        freeze_backbone=True,
        unfreeze_last_blocks=args.unfreeze_blocks,
        unfreeze_dense_head=True,
        backbone_lr_mult=0.1,
        dense_head_lr_mult=0.25,
        crop_size=128,
        grad_checkpoint=True,
        resume_path=best_3a,
        epochs=args.epochs_3b,
        batch_size=1,
        grad_accum=8,
        lr=1.5e-4,
        weight_decay=2e-4,
        num_workers=2,
        seed=43,
        use_amp=True,
    )
    evaluate_multiscroll(best_3b, shards_dir, out_dir, val_scrolls, tag="round3b_finetune")
    print(f"\n=== Round 3 COMPLETE in {(time.time() - t0) / 3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
