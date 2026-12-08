"""Comprehensive Round 3 Final Evaluation:
1. Per-volume (L2 9.6um vs L0 native 8.64/9.362um) & per-segment metrics on all 240 held-out cubes
   for Phase 3B best.pt (comparing raw vs 3D-flip TTA vs surface-gated ink probabilities!).
2. Runs judge-aligned 3D-to-2D flattened letter readability + off-sheet anti-bleeding evaluation
   (`eval_flattened_letters.py`) on BOTH completely unseen scrolls (PHerc0009B & PHerc0814).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.infer import load_model_from_checkpoint
from ink3d.train import best_threshold_f1, fast_pr_auc, fast_roc_auc


def eval_per_volume_and_tta(ckpt_path: Path, shards_dir: Path, out_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(ckpt_path, device=device, use_ema=True)
    norm_scheme = str(ckpt.get("normalization_scheme", "robust"))

    val_shards = sorted(shards_dir.glob("PHerc0009B_*.npz")) + sorted(shards_dir.glob("PHerc0814_*.npz"))
    by_vol: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    by_seg: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))

    amp_enabled = device.type == "cuda"
    native_bf16 = amp_enabled and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    with torch.no_grad():
        for p in val_shards:
            parts = p.stem.split("_")
            vol_key = f"{parts[0]}_{parts[1]}"
            seg_key = f"{parts[0]}_{parts[1]}_{parts[2]}"
            with np.load(p) as d:
                ct_raw = d["ct"]
                ct = normalize_crop_for_dinovol(ct_raw, scheme=norm_scheme)
                ink_t = d["ink_target"].astype(np.float32) / 255.0
                ink_m = d["ink_mask"].astype(np.float32) / 255.0
                off_m = d["offsheet_neg_mask"].astype(np.float32)

            x = torch.from_numpy(ct).unsqueeze(0).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out0 = model(x)
                ink0 = torch.sigmoid(out0["ink_logits"]).float()
                surf0 = torch.sigmoid(out0["surface_logits"]).float()
                # 4-view 3D flip TTA (identity + flip Z + flip Y + flip X)
                ink_tta = ink0.clone()
                surf_tta = surf0.clone()
                for axis in (2, 3, 4):
                    o_f = model(torch.flip(x, dims=(axis,)))
                    ink_tta += torch.flip(torch.sigmoid(o_f["ink_logits"]).float(), dims=(axis,))
                    surf_tta += torch.flip(torch.sigmoid(o_f["surface_logits"]).float(), dims=(axis,))
                ink_tta /= 4.0
                surf_tta /= 4.0

            ip0 = ink0.squeeze().cpu().numpy()
            ip_tta = ink_tta.squeeze().cpu().numpy()
            sp_tta = surf_tta.squeeze().cpu().numpy()
            ip_gated = ip_tta * (0.75 + 0.25 * sp_tta)

            on = ink_m >= 0.9
            if on.any():
                gt = (ink_t[on] >= 0.5).astype(np.float32)[::4]
                for bucket in (by_vol[vol_key], by_seg[seg_key]):
                    bucket["gt"].append(gt)
                    bucket["raw"].append(ip0[on][::4])
                    bucket["tta"].append(ip_tta[on][::4])
                    bucket["gated"].append(ip_gated[on][::4])
            off = off_m > 0.5
            if off.any():
                by_vol[vol_key]["off_raw"].append(ip0[off][::8])
                by_vol[vol_key]["off_tta"].append(ip_tta[off][::8])
                by_vol[vol_key]["off_gated"].append(ip_gated[off][::8])

    vol_summary = {}
    print("\n=== PER-VOLUME HELD-OUT BREAKDOWN (Phase 3B best.pt: Raw vs 4x-TTA vs Surface-Gated) ===")
    for vk in sorted(by_vol.keys()):
        b = by_vol[vk]
        yt = np.concatenate(b["gt"])
        rec = {"pos_rate_pct": round(float(yt.mean()) * 100, 2)}
        for mode in ("raw", "tta", "gated"):
            ys = np.concatenate(b[mode])
            auc = fast_roc_auc(yt, ys)
            ap = fast_pr_auc(yt, ys)
            thr, f1 = best_threshold_f1(yt, ys)
            off_v = float(np.concatenate(b[f"off_{mode}"]).mean()) if b[f"off_{mode}"] else 0.0
            pos_v = float(ys[yt >= 0.5].mean()) if (yt >= 0.5).any() else 0.0
            rec[mode] = {
                "roc_auc": round(auc, 4),
                "pr_auc": round(ap, 4),
                "f1": round(f1, 4),
                "thr": round(thr, 2),
                "pos_mean": round(pos_v, 4),
                "off_mean": round(off_v, 4),
                "contrast": round(pos_v / max(off_v, 1e-4), 2),
            }
        vol_summary[vk] = rec
        print(
            f"  {vk:26s} | raw={rec['raw']['roc_auc']:.4f}(AP {rec['raw']['pr_auc']:.3f}) | "
            f"4xTTA={rec['tta']['roc_auc']:.4f}(AP {rec['tta']['pr_auc']:.3f}, ratio={rec['tta']['contrast']}x) | "
            f"gated={rec['gated']['roc_auc']:.4f}(ratio={rec['gated']['contrast']}x)"
        )

    seg_summary = {}
    print("\n=== TOP & ALL HELD-OUT SEGMENTS (4x-TTA ROC-AUC) ===")
    for sk in sorted(by_seg.keys()):
        b = by_seg[sk]
        yt = np.concatenate(b["gt"])
        ys = np.concatenate(b["tta"])
        auc = fast_roc_auc(yt, ys)
        ap = fast_pr_auc(yt, ys)
        seg_summary[sk] = {"roc_auc": round(auc, 4), "pr_auc": round(ap, 4), "pos_pct": round(float(yt.mean()) * 100, 2)}
        print(f"  {sk:36s} | pos={yt.mean()*100:5.2f}% | TTA_AUC={auc:.4f} | AP={ap:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"checkpoint": str(ckpt_path), "epoch": int(ckpt.get("epoch", -1)), "per_volume": vol_summary, "per_segment": seg_summary}
    (out_dir / "eval_round3b_breakdown.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> int:
    work = Path(r"E:\vesuvius_3d_ink\3D-Ink-data")
    ckpt = work / "checkpoints" / "dinovol640k_v3_phase3b_finetune" / "best.pt"
    shards = work / "data" / "shards_v3_zerodrift_c128"
    out = work / "outputs"
    catalog = work / "manifests" / "zerodrift_v3_catalog.json"

    res = eval_per_volume_and_tta(ckpt, shards, out)

    # Pick highest-AUC segment on BOTH unseen scrolls for flattened 3D-to-2D letter evaluation!
    sys.path.insert(0, str(work / "scripts"))
    from eval_flattened_letters import evaluate_flattened_segment

    cat = json.loads(catalog.read_text(encoding="utf-8"))
    for sc, vid, tag in [
        ("PHerc0009B", "20250820154339", "round3b_flat_L2"),
        ("PHerc0814",  "20260309142202", "round3b_flat_L2"),
        ("PHerc0814",  "20250804134230", "round3b_flat_native9um"),
    ]:
        src = next(s for s in cat["sources"] if s["scroll_id"] == sc and s["volume_id"] == vid)
        best_idx = 0
        best_auc = -1.0
        for idx, seg in enumerate(src["paired_segments"]):
            sk = f"{sc}_{vid}_{seg['segment_id']}"
            if sk in res["per_segment"] and res["per_segment"][sk]["roc_auc"] > best_auc:
                best_auc = res["per_segment"][sk]["roc_auc"]
                best_idx = idx
        print(f"\n=== Running Flattened-Surface 3D Eval: {sc}/{vid} seg_idx={best_idx} (cube AUC={best_auc:.4f}) ===", flush=True)
        evaluate_flattened_segment(
            catalog_path=catalog,
            checkpoint_path=ckpt,
            out_dir=out,
            scroll_id=sc,
            volume_id=vid,
            segment_index=best_idx,
            uv_window_9um=320,
            crop_size=128,
            overlap=0.25,
            surface_gate_alpha=0.20,
            tag=tag,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
