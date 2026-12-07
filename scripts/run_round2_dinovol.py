"""Round 2 Two-Phase Hybrid DINOVOL-3D training + cross-scroll evaluation runner.

Phase 2A: Frozen official whitelisted DINOVOL 9.6 um (305k steps) backbone + 3.2M 3D FPN-UNet decoder.
Phase 2B: Unfreeze last 4 DINOVOL Transformer blocks + last 2 CNN stages with differential LR.
Phase 2C: Full held-out PHerc0814 evaluation (ROC-AUC, PR-AUC, F1, Surface Dice, Off-Sheet Bleed)
          + side-by-side 3D slice visualization PNG.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.infer import load_model_from_checkpoint
from ink3d.train import best_threshold_f1, fast_pr_auc, fast_roc_auc, train_model


def evaluate_and_visualize(ckpt_path: Path, shards_dir: Path, out_dir: Path, tag: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(ckpt_path, device=device, use_ema=True)
    norm_scheme = str(ckpt.get("normalization_scheme", "robust"))

    val_shards = sorted(shards_dir.glob("PHerc0814_*.npz"))
    all_gt, all_pr = [], []
    surf_inter, surf_denom = 0.0, 0.0
    off_sum, off_cnt = 0.0, 0.0
    air_sum, air_cnt = 0.0, 0.0
    pos_sum, pos_cnt = 0.0, 0.0
    neg_sum, neg_cnt = 0.0, 0.0
    best_vis = None

    amp_enabled = device.type == "cuda"
    native_bf16 = amp_enabled and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    with torch.no_grad():
        for p in val_shards:
            with np.load(p) as d:
                ct_raw = d["ct"]
                ct = normalize_crop_for_dinovol(ct_raw, scheme=norm_scheme)
                ink_t = d["ink_target"].astype(np.float32) / 255.0
                ink_m = d["ink_mask"].astype(np.float32) / 255.0
                surf_t = d["surface_target"].astype(np.float32) / 255.0
                off_m = d["offsheet_neg_mask"].astype(np.float32)

            x = torch.from_numpy(ct).unsqueeze(0).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(x)
                ink_p = torch.sigmoid(out["ink_logits"]).float().squeeze().cpu().numpy()
                surf_p = torch.sigmoid(out["surface_logits"]).float().squeeze().cpu().numpy()

            sp, sg = surf_p >= 0.5, surf_t >= 0.5
            surf_inter += float((sp & sg).sum())
            surf_denom += float(sp.sum() + sg.sum())

            on = ink_m >= 0.9
            if on.any():
                gt_bin = (ink_t[on] >= 0.5).astype(np.float32)
                pr = ink_p[on]
                all_gt.append(gt_bin[::4])
                all_pr.append(pr[::4])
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

    y_true = np.concatenate(all_gt)
    y_score = np.concatenate(all_pr)
    roc_auc = fast_roc_auc(y_true, y_score)
    pr_auc = fast_pr_auc(y_true, y_score)
    best_thr, best_f1 = best_threshold_f1(y_true, y_score)
    surf_dice = (2.0 * surf_inter) / max(surf_denom, 1.0)

    metrics = {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "epoch": int(ckpt.get("epoch", -1)),
        "held_out_scroll": "PHerc0814",
        "num_val_cubes": len(val_shards),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "best_thr": round(best_thr, 2),
        "best_f1": round(best_f1, 4),
        "surface_3d_dice": round(surf_dice, 4),
        "mean_prob_onsheet_ink": round(pos_sum / max(pos_cnt, 1.0), 4),
        "mean_prob_onsheet_noink": round(neg_sum / max(neg_cnt, 1.0), 4),
        "mean_prob_offsheet_guard": round(off_sum / max(off_cnt, 1.0), 4),
        "mean_prob_air": round(air_sum / max(air_cnt, 1.0), 4),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval_{tag}.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"=== EVAL [{tag}] ===\n{json.dumps(metrics, indent=2)}", flush=True)

    if best_vis is not None:
        _, ct_raw, surf_t, surf_p, ink_t, ink_p, name = best_vis
        z_best = int(np.argmax(ink_t.sum(axis=(1, 2))))
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes[0, 0].imshow(ct_raw[z_best], cmap="gray")
        axes[0, 0].set_title(f"Held-out PHerc0814 CT (z={z_best})")
        axes[0, 1].imshow(surf_t[z_best], cmap="viridis", vmin=0, vmax=1)
        axes[0, 1].set_title("GT Recto Surface")
        axes[0, 2].imshow(surf_p[z_best], cmap="viridis", vmin=0, vmax=1)
        axes[0, 2].set_title(f"Pred Recto Surface (3D Dice={surf_dice:.3f})")

        axes[1, 0].imshow(ink_t[z_best], cmap="inferno", vmin=0, vmax=1)
        axes[1, 0].set_title("GT 3D Projected Ink (2.4um)")
        axes[1, 1].imshow(ink_p[z_best], cmap="inferno", vmin=0, vmax=max(0.5, float(ink_p[z_best].max())))
        axes[1, 1].set_title(f"Pred 3D Ink Prob (max={ink_p[z_best].max():.2f})")
        axes[1, 2].imshow((ink_p[z_best] >= best_thr).astype(np.float32), cmap="inferno")
        axes[1, 2].set_title(f"Pred Ink @ thr={best_thr:.2f} (AUC={roc_auc:.3f}, AP={pr_auc:.3f})")

        for ax in axes.ravel():
            ax.axis("off")
        fig.suptitle(f"Round 2 DINOVOL-3D [{tag}] on Unseen PHerc0814 ({name})", fontsize=13)
        plt.tight_layout()
        png_path = out_dir / f"eval_{tag}_vis.png"
        plt.savefig(png_path, dpi=150)
        plt.close(fig)
        print(f"Saved visualization -> {png_path}", flush=True)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 2 Hybrid DINOVOL-3D Two-Phase Runner")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--dinovol-ckpt", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--epochs-2a", type=int, default=30)
    ap.add_argument("--epochs-2b", type=int, default=40)
    ap.add_argument("--unfreeze-blocks", type=int, default=4)
    ap.add_argument("--skip-2a", action="store_true")
    args = ap.parse_args()

    work = args.work_dir.resolve()
    shards_dir = args.shards_dir or (work / "data" / "shards_c128")
    ledger_path = work / "manifests" / "training_regions_used.json"
    out_dir = work / "outputs"
    ckpt_2a = work / "checkpoints" / "dinovol_c128_phase2a_frozen"
    ckpt_2b = work / "checkpoints" / "dinovol_c128_phase2b_finetune"

    t0 = time.time()
    if not args.skip_2a:
        print("\n=== Phase 2A: Frozen DINOVOL 9.6um Backbone + 3D FPN-UNet Decoder ===", flush=True)
        best_2a = train_model(
            shards_dir=shards_dir,
            out_dir=ckpt_2a,
            ledger_path=ledger_path,
            val_scrolls=["PHerc0814"],
            arch="dinovol",
            dinovol_ckpt=args.dinovol_ckpt,
            freeze_backbone=True,
            unfreeze_last_blocks=0,
            crop_size=128,
            grad_checkpoint=True,
            epochs=args.epochs_2a,
            batch_size=1,
            grad_accum=8,
            lr=5e-4,
            num_workers=2,
            seed=42,
            use_amp=True,
        )
        evaluate_and_visualize(best_2a, shards_dir, out_dir, tag="round2a_frozen")
    else:
        best_2a = ckpt_2a / "best.pt"

    print(f"\n=== Phase 2B: Unfreezing Last {args.unfreeze_blocks} DINOVOL Blocks + Top CNN Stages ===", flush=True)
    best_2b = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_2b,
        ledger_path=ledger_path,
        val_scrolls=["PHerc0814"],
        arch="dinovol",
        dinovol_ckpt=args.dinovol_ckpt,
        freeze_backbone=True,
        unfreeze_last_blocks=args.unfreeze_blocks,
        backbone_lr_mult=0.15,
        crop_size=128,
        grad_checkpoint=True,
        resume_path=best_2a,
        epochs=args.epochs_2b,
        batch_size=1,
        grad_accum=8,
        lr=1.5e-4,
        num_workers=2,
        seed=43,
        use_amp=True,
    )
    evaluate_and_visualize(best_2b, shards_dir, out_dir, tag="round2b_finetune")
    print(f"\n=== Round 2 COMPLETE in {(time.time()-t0)/3600:.2f} hours ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
