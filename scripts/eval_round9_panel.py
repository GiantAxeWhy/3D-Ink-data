"""Round 9 Hash-Verified 3-Model Panel Evaluator, Field-Cache Reblender, & Hard Go/No-Go Gate.

Fixes ALL Round 7/8 evaluation pitfalls:
1. Full-file SHA-256 checkpoint verification BEFORE resuming any cached `panel_{target}.json`:
   automatically invalidates and recomputes if ANY checkpoint hash, crop size, overlap, TTA, or
   tile mode differs (never silently reads stale results!).
2. Saves exact FP32 depth-stack field caches (`cache_{target}_fields.npz`) by default so arbitrary
   new weight blends can be evaluated offline in seconds (`--offline-reblend-only`).
3. Evaluates an expanded 17-weight Round 9 ensemble matrix (including `0.55/0.25/0.20`,
   `0.60/0.20/0.20`, `0.65/0.15/0.20`, `0.44/0.36/0.20`, `0.50/0.30/0.20`, etc.).
4. Automatically verifies the strict Hard Round 9 Go/No-Go Gate across ALL 6 locked targets
   (per-target AUC & Local64 floors + 7 aggregate floors).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_round7_panel import (
    LOCKED_PANEL_TARGETS,
    prepare_target_geometry,
    render_fixed_scale_comparison,
    run_0814_stripe_diagnostic,
)
from ink3d.compliance import validate_crop_physical_size
from ink3d.infer import load_model_from_checkpoint
from ink3d.panel_inference import (
    ALL_PANEL_OFFSETS,
    evaluate_depth_stack_metrics,
    reconstruct_ensemble_field,
    sample_panel_depth_stacks_rolling,
)

ROUND9_ENSEMBLE_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "slotA_solo":   (1.00, 0.00, 0.00),
    "slotB_solo":   (0.00, 1.00, 0.00),
    "slotC_solo":   (0.00, 0.00, 1.00),
    "AB_50_50":     (0.50, 0.50, 0.00),
    "AB_65_35":     (0.65, 0.35, 0.00),
    "AC_80_20":     (0.80, 0.00, 0.20),
    "BC_80_20":     (0.00, 0.80, 0.20),
    "ABC_65_15_20": (0.65, 0.15, 0.20),
    "ABC_60_20_20": (0.60, 0.20, 0.20),
    "ABC_55_25_20": (0.55, 0.25, 0.20),
    "ABC_50_30_20": (0.50, 0.30, 0.20),
    "ABC_44_36_20": (0.44, 0.36, 0.20),
    "ABC_35_45_20": (0.35, 0.45, 0.20),
    "ABC_25_55_20": (0.25, 0.55, 0.20),
    "ABC_55_30_15": (0.55, 0.30, 0.15),
    "ABC_40_45_15": (0.40, 0.45, 0.15),
    "ABC_50_40_10": (0.50, 0.40, 0.10),
}

ROUND9_ALPHAS: tuple[float, ...] = (0.0, 0.20)
ROUND9_GATE_SOURCES: tuple[str, ...] = ("self", "r7")

ROUND9_HERO_CONFIGS: list[tuple[str, float, str]] = [
    ("slotA_solo",   0.00, "self"),
    ("slotB_solo",   0.00, "self"),
    ("slotC_solo",   0.00, "self"),
    ("ABC_55_25_20", 0.00, "self"),
    ("ABC_44_36_20", 0.00, "self"),
    ("ABC_55_25_20", 0.20, "r7"),
]

# Hard Round 9 Go/No-Go Gate (GPT Section 7.1 verbatim)
ROUND9_TARGET_FLOORS: dict[str, tuple[float, float]] = {
    "nat864_0009B":   (0.850, 0.818),
    "nat936_0814":    (0.720, 0.705),
    "blind864_0306B": (0.690, 0.760),
    "curL2_0009B":    (0.860, 0.817),
    "curL2_0814":     (0.835, 0.847),
    "curNat936_w044": (0.790, 0.740),
}
ROUND9_MACRO_FLOORS: dict[str, float] = {
    "macro_auc": 0.790,
    "macro_ap": 0.675,
    "macro_local64_auc": 0.782,
    "native_local64_auc": 0.765,
    "native_macro_auc": 0.755,
    "mean_CP": 1.70,
    "mean_D_gain": 0.065,
}


def sha256_file_full(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def is_valid_cached_target(
    cached: dict[str, Any],
    expected_ckpts: dict[str, dict[str, Any]],
    *,
    crop_size: int,
    overlap: float,
    tta_mode: int,
    tile_mode: str,
) -> bool:
    """Strictly validate full SHA-256 hashes & inference params before trusting a cached target JSON."""
    ev = cached.get("eval_settings")
    if not isinstance(ev, dict):
        return False
    if (
        int(ev.get("crop_size", -1)) != int(crop_size)
        or abs(float(ev.get("overlap", -1.0)) - float(overlap)) > 1e-6
        or int(ev.get("tta_mode", -1)) != int(tta_mode)
        or str(ev.get("tile_mode", "")) != str(tile_mode)
    ):
        return False
    ck = cached.get("checkpoints")
    if not isinstance(ck, dict):
        return False
    for slot in ("slotA", "slotB", "slotC"):
        if slot not in ck or slot not in expected_ckpts:
            return False
        if str(ck[slot].get("sha256", "")) != str(expected_ckpts[slot]["sha256"]):
            return False
    return True


def evaluate_round9_go_gate(row: dict[str, Any]) -> dict[str, Any]:
    """Evaluate strict Round 9 Go/No-Go Gate (all per-target + aggregate floors must pass!)."""
    checks: dict[str, dict[str, Any]] = {}
    failed: list[str] = []

    p_auc = row.get("per_target_auc", {})
    p_l64 = row.get("per_target_local64", {})
    for tgt, (auc_min, l64_min) in ROUND9_TARGET_FLOORS.items():
        if tgt not in p_auc or tgt not in p_l64:
            checks[f"{tgt}.present"] = {"value": None, "floor": "required", "passed": False}
            failed.append(f"{tgt}.present")
            continue
        va = float(p_auc[tgt])
        vl = float(p_l64[tgt])
        ok_a = va >= auc_min
        ok_l = vl >= l64_min
        checks[f"{tgt}.auc"] = {"value": round(va, 4), "floor": auc_min, "passed": ok_a}
        checks[f"{tgt}.l64"] = {"value": round(vl, 4), "floor": l64_min, "passed": ok_l}
        if not ok_a:
            failed.append(f"{tgt}.auc ({va:.4f} < {auc_min:.3f})")
        if not ok_l:
            failed.append(f"{tgt}.l64 ({vl:.4f} < {l64_min:.3f})")

    for key, floor in ROUND9_MACRO_FLOORS.items():
        val = float(row.get(key, -1e9))
        ok = val >= floor
        checks[key] = {"value": round(val, 5), "floor": floor, "passed": ok}
        if not ok:
            failed.append(f"{key} ({val:.4f} < {floor:.3f})")

    total = len(checks)
    passed_cnt = total - len(failed)
    return {
        "passed": len(failed) == 0,
        "passed_count": passed_cnt,
        "total_checks": total,
        "failed_checks": failed,
        "checks": checks,
    }


def _sync_file(src: Path, backup_dir: Path | None) -> None:
    if backup_dir is None or not src.exists():
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, backup_dir / src.name)
    except OSError as exc:
        print(f"[sync warning] {src.name}: {exc}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 9 Hash-Verified 3-Model Panel Evaluator & Go/No-Go Gate")
    ap.add_argument("--catalog", type=Path, default=Path("manifests/curated_native_v7_catalog.json"))
    ap.add_argument("--ckpt-a", type=Path, required=True, help="Slot A checkpoint (e.g., R6 EMA or R9-Generalist)")
    ap.add_argument("--ckpt-b", type=Path, required=True, help="Slot B checkpoint (e.g., R9-Generalist or WiSE-FT or 8r6_ft)")
    ap.add_argument("--ckpt-c", type=Path, required=True, help="Slot C checkpoint (e.g., 8b_ep04 640k)")
    ap.add_argument("--slot-names", nargs=3, default=["slotA", "slotB", "slotC"])
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/round9_panel"))
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--overlap", type=float, default=0.50)
    ap.add_argument("--tta-mode", type=int, choices=(1, 4, 8), default=4)
    ap.add_argument("--tile-mode", choices=("legacy", "centered", "global_lattice"), default="centered")
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--skip-0814-diag", action="store_true")
    ap.add_argument("--no-save-field-cache", action="store_true")
    ap.add_argument("--offline-reblend-only", action="store_true", help="Re-evaluate all weights strictly from existing cache_*_fields.npz")
    args = ap.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cat = json.loads(args.catalog.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_hashes = {
        "slotA": {"label": args.slot_names[0], "path": str(args.ckpt_a), "sha256": sha256_file_full(args.ckpt_a), "bytes": os.path.getsize(args.ckpt_a)},
        "slotB": {"label": args.slot_names[1], "path": str(args.ckpt_b), "sha256": sha256_file_full(args.ckpt_b), "bytes": os.path.getsize(args.ckpt_b)},
        "slotC": {"label": args.slot_names[2], "path": str(args.ckpt_c), "sha256": sha256_file_full(args.ckpt_c), "bytes": os.path.getsize(args.ckpt_c)},
    }
    eval_settings = {
        "crop_size": int(args.crop_size),
        "overlap": float(args.overlap),
        "tta_mode": int(args.tta_mode),
        "tile_mode": str(args.tile_mode),
    }
    print("Round 9 Panel Checkpoints (full SHA-256 verified):", json.dumps(ckpt_hashes, indent=2), flush=True)

    models_and_norms: list[tuple[torch.nn.Module, str]] | None = None
    m_c: torch.nn.Module | None = None
    if not args.offline_reblend_only:
        m_a, c_a = load_model_from_checkpoint(args.ckpt_a, device=device, use_ema=True, crop_size_override=args.crop_size)
        m_b, c_b = load_model_from_checkpoint(args.ckpt_b, device=device, use_ema=True, crop_size_override=args.crop_size)
        m_c, c_c = load_model_from_checkpoint(args.ckpt_c, device=device, use_ema=True, crop_size_override=args.crop_size)
        models_and_norms = [
            (m_a, str(c_a.get("normalization_scheme", "robust"))),
            (m_b, str(c_b.get("normalization_scheme", "robust"))),
            (m_c, str(c_c.get("normalization_scheme", "robust"))),
        ]

    selected_targets = [
        t for t in LOCKED_PANEL_TARGETS if (not args.targets or t[0] in set(args.targets))
    ]
    all_target_results: dict[str, Any] = {}
    locked_windows_out: dict[str, Any] = {}
    t_global = time.time()

    for short_name, scroll_id, vol_id, seg_id in selected_targets:
        per_target_json = out_dir / f"panel_{short_name}.json"
        if per_target_json.exists() and not args.offline_reblend_only:
            cached = json.loads(per_target_json.read_text(encoding="utf-8"))
            if is_valid_cached_target(
                cached,
                ckpt_hashes,
                crop_size=args.crop_size,
                overlap=args.overlap,
                tta_mode=args.tta_mode,
                tile_mode=args.tile_mode,
            ):
                print(f"\n[hash-verified resume] Loaded cached target results from {per_target_json}", flush=True)
                all_target_results[short_name] = cached
                locked_windows_out[short_name] = cached["window_provenance"]
                continue
            print(f"\n[cache invalidated] {per_target_json} checkpoint SHA-256 or eval settings mismatch -> recomputing!", flush=True)

        cache_path = out_dir / f"cache_{short_name}_fields.npz"
        if args.offline_reblend_only:
            if not cache_path.exists():
                raise FileNotFoundError(f"--offline-reblend-only requires existing {cache_path}")
            with np.load(cache_path) as zf:
                valid_all = zf["valid_all"]
                gt_patch = zf["gt_patch"]
                sup_patch = zf["sup_patch"]
                ok_2d = zf["ok"]
                stacks = {k: zf[k] for k in zf.files if k in ("A5", "A6", "A7", "B55", "B66", "B77", "B57", "B67", "S7")}
            win_prov = json.loads(per_target_json.read_text(encoding="utf-8"))["window_provenance"] if per_target_json.exists() else {}
            timing = {"offline_reblend": True}
        else:
            assert models_and_norms is not None
            print(f"\n================ Round 9 Panel: {short_name} ({scroll_id}/{seg_id}) ================", flush=True)
            geom = prepare_target_geometry(cat, scroll_id, vol_id, seg_id, win_h=512, win_w=512, roi_pad=20)
            validate_crop_physical_size((args.crop_size, args.crop_size, args.crop_size), geom["window_provenance"]["pixel_size_um"])
            win_prov = geom["window_provenance"]
            gt_patch, sup_patch, ok_2d = geom["gt_patch"], geom["sup_patch"], geom["ok"]

            stacks, valid_all, timing = sample_panel_depth_stacks_rolling(
                geom["ct_vol"],
                models_and_norms,
                geom["px"], geom["py"], geom["pz"],
                geom["nx"], geom["ny"], geom["nz"],
                ok_2d,
                roi_start_zyx=geom["roi_start"],
                roi_end_zyx=geom["roi_end"],
                crop_size=args.crop_size,
                overlap=args.overlap,
                tta_mode=args.tta_mode,
                tile_mode=args.tile_mode,
                offsets=ALL_PANEL_OFFSETS,
                device=device,
            )
            print(f"  Completed 3-model pass in {timing['elapsed_sec']}s ({timing['processed_tiles']} tiles).", flush=True)

            if not args.no_save_field_cache:
                np.savez_compressed(
                    cache_path,
                    valid_all=valid_all,
                    gt_patch=gt_patch,
                    sup_patch=sup_patch,
                    ok=ok_2d,
                    offsets=np.asarray(ALL_PANEL_OFFSETS, dtype=np.float32),
                    **stacks,
                )
                _sync_file(cache_path, args.backup_dir)

        locked_windows_out[short_name] = win_prov
        configs_out: dict[str, dict[str, Any]] = {}
        hero_panels: list[tuple[str, np.ndarray, dict[str, Any]]] = []
        hero_set = set(ROUND9_HERO_CONFIGS)

        for cfg_name, weights in ROUND9_ENSEMBLE_WEIGHTS.items():
            for gate_src in ROUND9_GATE_SOURCES:
                for alpha in ROUND9_ALPHAS:
                    if alpha == 0.0 and gate_src == "r7":
                        continue
                    key = f"{cfg_name}|gate={gate_src}|a={alpha:.2f}"
                    comb_stack = reconstruct_ensemble_field(stacks, weights, alpha, gate_source=gate_src)
                    metrics, recto_2d, _ = evaluate_depth_stack_metrics(
                        comb_stack, valid_all, ALL_PANEL_OFFSETS, gt_patch, sup_patch, ok_2d
                    )
                    is_hero = (cfg_name, alpha, gate_src) in hero_set
                    if not is_hero:
                        metrics = {k: v for k, v in metrics.items() if not k.startswith("depth_profile_")}
                    configs_out[key] = metrics
                    if is_hero:
                        lbl = cfg_name.replace("slotA", args.slot_names[0]).replace("slotB", args.slot_names[1]).replace("slotC", args.slot_names[2])
                        hero_panels.append((f"{lbl}\n{gate_src}@{alpha:.2f}", recto_2d, metrics))

        png_path = out_dir / f"panel_{short_name}_fixed_scale.png"
        render_fixed_scale_comparison(
            gt_patch,
            sup_patch,
            hero_panels[:6],
            png_path,
            title=f"{short_name} [{args.slot_names[0]} / {args.slot_names[1]} / {args.slot_names[2]}]",
        )
        _sync_file(png_path, args.backup_dir)

        target_payload = {
            "short_name": short_name,
            "eval_settings": eval_settings,
            "window_provenance": win_prov,
            "timing": timing,
            "checkpoints": ckpt_hashes,
            "configs": configs_out,
        }
        tmp_json = out_dir / f".panel_{short_name}.json.tmp"
        tmp_json.write_text(json.dumps(target_payload, indent=2) + "\n", encoding="utf-8")
        tmp_json.replace(per_target_json)
        _sync_file(per_target_json, args.backup_dir)
        all_target_results[short_name] = target_payload

        ranked_t = sorted(configs_out.items(), key=lambda kv: kv[1]["local_64x64_roc_auc"], reverse=True)[:5]
        print(f"  Top-5 configs on {short_name} (by Local64 AUC):", flush=True)
        for k, m in ranked_t:
            print(
                f"    {k:34s} | AUC={m['flattened_roc_auc']:.4f} | L64={m['local_64x64_roc_auc']:.4f} | "
                f"AP={m['flattened_pr_auc']:.4f} | CP={m['pos_depth_contrast_CP']:.2f}x | "
                f"Dgain={m['ink_sep_localization_gain_D0_minus_D4p5']:+.4f}",
                flush=True,
            )

        if short_name == "nat936_0814" and not args.skip_0814_diag and not args.offline_reblend_only and m_c is not None and models_and_norms is not None:
            print("\n================ PHerc0814 Slot-C Branch Diagnostic ================", flush=True)
            run_0814_stripe_diagnostic(geom, m_c, models_and_norms[2][1], device, out_dir, crop_size=args.crop_size, overlap=args.overlap, tta_mode=1)
            _sync_file(out_dir / "diag_0814_stripe_and_tiling.json", args.backup_dir)
            _sync_file(out_dir / "diag_0814_r7_branches.png", args.backup_dir)

    common_keys = sorted(set.intersection(*(set(v["configs"].keys()) for v in all_target_results.values()))) if all_target_results else []
    leaderboard: list[dict[str, Any]] = []
    for key in common_keys:
        aucs = [all_target_results[t]["configs"][key]["flattened_roc_auc"] for t in all_target_results]
        l64s = [all_target_results[t]["configs"][key]["local_64x64_roc_auc"] for t in all_target_results]
        aps = [all_target_results[t]["configs"][key]["flattened_pr_auc"] for t in all_target_results]
        cps = [all_target_results[t]["configs"][key]["pos_depth_contrast_CP"] for t in all_target_results]
        cns = [all_target_results[t]["configs"][key]["neg_depth_contrast_CN"] for t in all_target_results]
        d_gains = [all_target_results[t]["configs"][key]["ink_sep_localization_gain_D0_minus_D4p5"] for t in all_target_results]
        native_targets = [t for t in all_target_results if t.startswith(("nat", "blind"))]
        nat_l64 = float(np.mean([all_target_results[t]["configs"][key]["local_64x64_roc_auc"] for t in native_targets])) if native_targets else float(np.mean(l64s))
        nat_auc = float(np.mean([all_target_results[t]["configs"][key]["flattened_roc_auc"] for t in native_targets])) if native_targets else float(np.mean(aucs))
        row: dict[str, Any] = {
            "config": key,
            "macro_auc": round(float(np.mean(aucs)), 4),
            "macro_local64_auc": round(float(np.mean(l64s)), 4),
            "native_macro_auc": round(nat_auc, 4),
            "native_local64_auc": round(nat_l64, 4),
            "macro_ap": round(float(np.mean(aps)), 4),
            "mean_CP": round(float(np.mean(cps)), 3),
            "mean_CN": round(float(np.mean(cns)), 3),
            "mean_D_gain": round(float(np.mean(d_gains)), 5),
            "per_target_local64": {t: all_target_results[t]["configs"][key]["local_64x64_roc_auc"] for t in all_target_results},
            "per_target_auc": {t: all_target_results[t]["configs"][key]["flattened_roc_auc"] for t in all_target_results},
        }
        row["go_gate"] = evaluate_round9_go_gate(row)
        leaderboard.append(row)

    leaderboard.sort(
        key=lambda r: (
            int(r["go_gate"]["passed"]),
            r["go_gate"]["passed_count"],
            0.50 * r["macro_auc"] + 0.50 * r["native_local64_auc"],
        ),
        reverse=True,
    )

    summary_path = out_dir / "round9_panel_summary.json"
    summary_payload = {
        "elapsed_min": round((time.time() - t_global) / 60.0, 2),
        "slot_names": args.slot_names,
        "eval_settings": eval_settings,
        "checkpoints": ckpt_hashes,
        "locked_windows": locked_windows_out,
        "any_go_gate_passed": any(r["go_gate"]["passed"] for r in leaderboard),
        "leaderboard_top20": leaderboard[:20],
        "leaderboard_all": leaderboard,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    _sync_file(summary_path, args.backup_dir)

    print(f"\n================ ROUND 9 PANEL LEADERBOARD ({' / '.join(args.slot_names)}) ================", flush=True)
    for row in leaderboard[:15]:
        gg = row["go_gate"]
        g_str = f"PASS({gg['passed_count']}/{gg['total_checks']})" if gg["passed"] else f"FAIL({gg['passed_count']}/{gg['total_checks']})"
        print(
            f"{row['config']:30s} | {g_str:12s} | MacAUC={row['macro_auc']:.4f} | NatAUC={row['native_macro_auc']:.4f} | "
            f"NatL64={row['native_local64_auc']:.4f} | MacL64={row['macro_local64_auc']:.4f} | "
            f"AP={row['macro_ap']:.4f} | CP={row['mean_CP']:.2f}x | Dg={row['mean_D_gain']:+.4f}",
            flush=True,
        )
    if leaderboard:
        top = leaderboard[0]
        print(f"\nTop candidate Go/No-Go verdict ({top['config']}): passed={top['go_gate']['passed']}", flush=True)
        if top["go_gate"]["failed_checks"]:
            print("  Failed checks:", top["go_gate"]["failed_checks"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
