"""Build Round 8 Clean-Label, Neighbor-Safe, Direct-Recto 3D Ink Dataset (`shards_v8_clean_c192`).

Fixes ALL verified Round 7 data & projection defects identified in the Post-Round 7 audit:
1. Authoritative `UVGridMapping` (P0.5): preserves exact original `(orig_h, orig_w)` affine through
   `downsample=2` on L2 curated segments — eliminates the reproduced 3.46-voxel coordinate shift!
2. Neighbor-Safe Off-Sheet Guards (P0.4): fetches `surface-m7` BEFORE guard finalization and
   dilates `protected_surface_mask = (m7 >= 0.25) | target_surface | on_sheet` so Sheet A's
   off-sheet negative guard NEVER trains against Sheet B's real ink! Logs exact rejection stats.
3. Separated Normal-Distance Gaussian Weight (P0.6): saves explicit `ink_loss_weight` (`uint8`)
   alongside binary `ink_mask` so Gaussian normal concentration survives into the loss gradient.
4. Direct Differentiable Recto Supervision Samples (P1.1): saves 4,096 stratified floating-point
   supervised `(uv_zyx, uv_normals_zyx, uv_ink_target, uv_tile_id)` points per cube for direct
   `grid_sample` recto BCE, within-tile stroke-vs-papyrus ranking, and depth-margin losses!
5. Conservative Dual-Reader Agreement & Honest Verified Blank Hard Negatives (P1.2):
   - Dual readers require `both >= 0.65` (confident ink) or `both <= 0.25` (confident blank) for
     full-confidence supervision, masking out ambiguous `[0.25, 0.65]` disagreements!
   - Clean blank hard negatives require BOTH `positive_ink_voxels == 0` AND `max(ink_target) < 0.25`
     across `>= 4,000` supervised voxels!
   - Excludes unverified `PHercParis4` dense `ink3d` by default (`--include-paris4-ink3d` opt-in).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ink3d.compliance import (
    TrainingRegion,
    audit_ledger_file,
    validate_crop_physical_size,
    validate_training_region,
)
from ink3d.dataset_builder import choose_candidate_origins_from_surface
from ink3d.tifxyz_projector import (
    UVGridMapping,
    load_curated_ink_label_2d,
    load_dual_reader_consensus_2d,
    load_ink_map_2d,
    load_tifxyz,
    project_2d_ink_to_3d_crop,
    sanitize_offsheet_guard,
)
from ink3d.zarr_io import open_ome_zarr_array, read_subvolume_padded

from build_round7_dataset import (
    ROUND7_SOURCE_BUDGETS,
    flush_ledger,
    pick_segments_for_source,
    scale_surface_coords,
    supervised_grid_mask,
)


def build_round8_dataset(
    catalog_path: Path,
    out_dir: Path,
    ledger_path: Path,
    *,
    crop_size: int = 192,
    scale_budget: float = 1.0,
    workers: int = 10,
    seed: int = 808,
    max_uv_samples: int = 4096,
    normal_sigma: float = 0.85,
    include_paris4_ink3d: bool = False,
    only_scrolls: list[str] | None = None,
) -> list[dict[str, Any]]:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Strict ledger load (no orphan filename guessing!)
    all_regions: list[dict[str, Any]] = []
    seen_cube_ids: set[str] = set()
    if ledger_path.exists():
        old = json.loads(ledger_path.read_text(encoding="utf-8"))
        for r in old.get("regions", []):
            cid = str(r.get("cube_id", ""))
            if cid and cid not in seen_cube_ids and (out_dir / f"{cid}.npz").exists():
                seen_cube_ids.add(cid)
                all_regions.append(r)

    only_set = set(only_scrolls) if only_scrolls else None
    t_start = time.time()
    guard_audit_totals: dict[str, dict[str, int]] = {}

    for src in cat["sources"]:
        scroll_id = src["scroll_id"]
        vid = src["volume_id"]
        domain = str(src["domain"])
        split = str(src["split"])
        if only_set and scroll_id not in only_set:
            continue

        budget = dict(
            ROUND7_SOURCE_BUDGETS.get(
                (scroll_id, vid),
                {"target_total": 80, "max_segs": 4, "cubes_per_seg": 20, "ink3d_cubes": 0, "min_dist_frac": 0.50},
            )
        )
        if not include_paris4_ink3d:
            budget["ink3d_cubes"] = 0
            if scroll_id == "PHercParis4":
                budget["target_total"] = 200  # strictly curated human-marked Scroll 1!

        target_total = max(1, int(round(budget["target_total"] * scale_budget)))
        max_segs = max(1, int(budget["max_segs"]))
        cubes_per_seg = max(1, int(round(budget["cubes_per_seg"] * scale_budget)))
        min_dist_frac = float(budget.get("min_dist_frac", 0.50))

        existing_for_src = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_"))
        if existing_for_src >= target_total:
            print(f"\n=== [{scroll_id} / {vid} | {domain}] ALREADY COMPLETE ({existing_for_src}/{target_total}) ===", flush=True)
            continue

        zarr_level = int(src["zarr_level"])
        coord_div = float(src["coord_div"])
        eff_px = float(src["effective_pixel_size_um"])
        validate_crop_physical_size((crop_size, crop_size, crop_size), eff_px)

        all_segs = [s for s in src["paired_segments"] if s.get("split") != "val_transfer"]
        if not all_segs:
            continue

        ct_arr = open_ome_zarr_array(src["ome_zarr_url"], level=zarr_level)
        vol_shape = tuple(int(x) for x in ct_arr.shape[:3])
        surf_arr = None
        if src.get("surface_m7_url"):
            try:
                sa = open_ome_zarr_array(src["surface_m7_url"], level=0)
                if tuple(int(x) for x in sa.shape[:3]) == vol_shape:
                    surf_arr = sa
            except Exception:
                surf_arr = None

        chosen_segs = pick_segments_for_source(all_segs, max_segs=max_segs + 2, max_mb=180.0)
        stride_uv = 2 if coord_div >= 3.5 else 1
        src_guard_stats = guard_audit_totals.setdefault(f"{scroll_id}/{vid}", {"cand": 0, "rej": 0, "safe": 0})

        for s_i, seg in enumerate(chosen_segs, start=1):
            cur_for_src = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_"))
            if cur_for_src >= target_total:
                break

            seg_id = seg["segment_id"]
            label_kind = str(seg.get("label_kind", "teacher_tif"))
            is_curated = label_kind == "curated_zarr"
            reg_kind = str(seg.get("registration", "native" if zarr_level == 0 else "transferred"))
            source_weight = 1.0 if (is_curated and reg_kind == "native") else (0.90 if is_curated else 0.85)
            existing_seg = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_{seg_id}_"))
            if existing_seg >= cubes_per_seg:
                continue

            t_seg = time.time()
            try:
                surface = scale_surface_coords(load_tifxyz(seg["tifxyz_url"]), coord_div)
                sup_2d: np.ndarray | None = None
                if is_curated:
                    ds_cur = 2 if coord_div >= 3.5 else 1
                    ink_2d, sup_2d, cur_meta = load_curated_ink_label_2d(
                        seg["ink_url"], seg.get("supervision_url"), downsample=ds_cur, return_meta=True
                    )
                    if sup_2d is None:
                        print(f"  [fail-closed] Skipping curated {scroll_id}/{seg_id} with missing supervision.zarr", flush=True)
                        continue
                    uv_mapping = UVGridMapping.from_surface_and_shape(
                        surface, int(cur_meta["orig_h"]), int(cur_meta["orig_w"]), downsample=int(cur_meta["downsample"])
                    )
                    eff_stride_uv = 1
                elif label_kind == "dual_reader_tif" and seg.get("ink_url_secondary"):
                    # Stricter conservative consensus: confident ink (>=0.65) or clean blank (<=0.25)
                    ink_2d, sup_2d = load_dual_reader_consensus_2d(
                        seg["ink_url"], seg["ink_url_secondary"], low_thr=0.25, high_thr=0.65, max_disagreement=0.18
                    )
                    uv_mapping = UVGridMapping.from_surface_and_shape(surface, ink_2d.shape[0], ink_2d.shape[1], downsample=1)
                    eff_stride_uv = stride_uv
                else:
                    ink_2d = load_ink_map_2d(seg["ink_url"])
                    uv_mapping = UVGridMapping.from_surface_and_shape(surface, ink_2d.shape[0], ink_2d.shape[1], downsample=1)
                    eff_stride_uv = stride_uv
            except Exception as exc:
                print(f"  Skip {scroll_id}/{seg_id}: {exc}", flush=True)
                continue

            need_here = min(cubes_per_seg - existing_seg, target_total - cur_for_src)
            cand_valid = supervised_grid_mask(surface, ink_2d.shape[:2], sup_2d)
            if not np.any(cand_valid):
                cand_valid = surface.valid
            origins = choose_candidate_origins_from_surface(
                surface.x, surface.y, surface.z, cand_valid,
                vol_shape_zyx=vol_shape, crop_size=crop_size,
                max_cubes=max(need_here * 6, 40), rng=rng, min_center_dist_frac=min_dist_frac,
            )

            max_hard_neg = max(1, int(round(need_here * 0.25))) if split == "train" else max(1, int(round(need_here * 0.15)))
            hard_neg_kept = 0
            good_jobs: list[tuple[tuple[int, int, int], str, Any, bool]] = []
            for z0, y0, x0 in origins:
                if len(good_jobs) >= need_here:
                    break
                cube_id = f"{scroll_id}_{vid}_{seg_id}_z{z0}_y{y0}_x{x0}_c{crop_size}"
                if cube_id in seen_cube_ids:
                    continue
                z1, y1, x1 = z0 + crop_size, y0 + crop_size, x0 + crop_size
                validate_training_region(
                    TrainingRegion(scroll_id, vid, z0, z1, y0, y1, x0, x1, eff_px, source=f"{seg_id}:{seg['recipe']}:L{zarr_level}")
                )
                proj = project_2d_ink_to_3d_crop(
                    surface,
                    ink_2d,
                    crop_origin_zyx=(z0, y0, x0),
                    crop_shape_zyx=(crop_size, crop_size, crop_size),
                    supervision_mask_2d=sup_2d,
                    uv_mapping=uv_mapping,
                    guard_dilate_iters=1,
                    ink_slab_half_voxels=1.0,
                    normal_sigma=normal_sigma,
                    surface_slab_half_voxels=1.0,
                    offsheet_guard_range=(3.0, 5.5),
                    sample_stride_uv=eff_stride_uv,
                    max_uv_samples=max_uv_samples,
                    sample_rng=rng,
                )
                if proj.supervised_voxels < 1500:
                    continue
                on_sh = proj.ink_mask >= 0.9
                max_on = float(proj.ink_target[on_sh].max()) if np.any(on_sh) else 0.0
                # Honest verified clean-blank hard negative: strictly 0 ink AND max target < 0.25!
                is_verified_blank = (proj.positive_ink_voxels == 0) and (max_on < 0.25)
                if proj.positive_ink_voxels < 80:
                    if not (is_verified_blank and proj.supervised_voxels >= 4000 and hard_neg_kept < max_hard_neg):
                        continue
                    hard_neg_kept += 1
                good_jobs.append(((z0, y0, x0), cube_id, proj, is_verified_blank))

            def _stream_and_save(job: tuple[tuple[int, int, int], str, Any, bool]) -> tuple[dict[str, Any] | None, dict[str, int]]:
                (z0, y0, x0), cube_id, proj, is_verified_blank = job
                z1, y1, x1 = z0 + crop_size, y0 + crop_size, x0 + crop_size
                ct_cube = read_subvolume_padded(ct_arr, z0, z1, y0, y1, x0, x1)
                if np.count_nonzero(ct_cube) < ct_cube.size * 0.05:
                    return None, {}
                surface_target = proj.surface_target
                offsheet_safe = proj.offsheet_neg_mask
                gstats: dict[str, int] = {"candidate_guard_voxels": int((offsheet_safe > 0).sum()), "conflict_rejected_voxels": 0, "safe_guard_voxels": int((offsheet_safe > 0).sum())}

                if surf_arr is not None:
                    sp = read_subvolume_padded(surf_arr, z0, z1, y0, y1, x0, x1).astype(np.float32)
                    if sp.max() > 1.0:
                        sp /= 255.0
                    sp = np.clip(sp, 0.0, 1.0)
                    surface_target = np.maximum(surface_target, sp)
                    # P0.4 FIX: Re-sanitize off-sheet guard against dilated M7 neighboring surfaces!
                    protected = (proj.surface_target > 0.5) | (proj.ink_mask >= 0.9) | (sp >= 0.25)
                    offsheet_safe, gstats = sanitize_offsheet_guard(offsheet_safe, protected, dilate_iters=1)
                    surface_mask_u8 = np.full(ct_cube.shape, 255, dtype=np.uint8)
                else:
                    sm_bool = (proj.surface_target > 0.5) | (proj.ink_mask >= 0.9) | (offsheet_safe > 0.5)
                    surface_mask_u8 = np.where(sm_bool, np.uint8(255), np.uint8(0))

                ink_lw = proj.ink_loss_weight if proj.ink_loss_weight is not None else np.ones_like(proj.ink_target)
                save_kwargs: dict[str, Any] = {
                    "ct": ct_cube,
                    "ink_target": (proj.ink_target * 255.0).round().astype(np.uint8),
                    "ink_mask": (np.where(proj.ink_mask >= 0.9, 255, 0)).astype(np.uint8),
                    "ink_loss_weight": (np.clip(ink_lw, 0.0, 1.0) * 255.0).round().astype(np.uint8),
                    "surface_target": (surface_target * 255.0).round().astype(np.uint8),
                    "surface_mask": surface_mask_u8,
                    "offsheet_neg_mask": (offsheet_safe > 0.5).astype(np.uint8),
                    "is_curated": np.bool_(is_curated),
                    "source_weight": np.float32(source_weight),
                    "pixel_size_um": np.float32(eff_px),
                }
                if proj.uv_samples is not None:
                    save_kwargs.update(proj.uv_samples)

                shard_path = out_dir / f"{cube_id}.npz"
                np.savez_compressed(shard_path, **save_kwargs)
                rec = {
                    "cube_id": cube_id,
                    "shard_file": shard_path.name,
                    "scroll_id": scroll_id,
                    "volume_id": vid,
                    "segment_id": seg_id,
                    "domain": domain,
                    "split": split,
                    "label_kind": label_kind,
                    "registration": reg_kind,
                    "ink_recipe": seg["recipe"],
                    "zarr_level": zarr_level,
                    "pixel_size_um": eff_px,
                    "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
                    "supervised_voxels": int(proj.supervised_voxels),
                    "positive_ink_voxels": int(proj.positive_ink_voxels),
                    "is_verified_blank": bool(is_verified_blank),
                    "guard_conflict_rejected": int(gstats.get("conflict_rejected_voxels", 0)),
                }
                return rec, gstats

            saved_here = 0
            hn_saved = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for fut in as_completed([ex.submit(_stream_and_save, j) for j in good_jobs]):
                    try:
                        rec, gs = fut.result()
                    except Exception as exc:
                        print(f"    cube fetch error: {exc}", flush=True)
                        continue
                    if rec is not None:
                        seen_cube_ids.add(rec["cube_id"])
                        all_regions.append(rec)
                        saved_here += 1
                        if rec["is_verified_blank"]:
                            hn_saved += 1
                        src_guard_stats["cand"] += int(gs.get("candidate_guard_voxels", 0))
                        src_guard_stats["rej"] += int(gs.get("conflict_rejected_voxels", 0))
                        src_guard_stats["safe"] += int(gs.get("safe_guard_voxels", 0))

            flush_ledger(ledger_path, all_regions)
            rej_pct = 100.0 * src_guard_stats["rej"] / max(src_guard_stats["cand"], 1)
            print(
                f"  [{scroll_id} | {domain}] seg {s_i:02d}/{len(chosen_segs):02d} ({seg_id}) -> "
                f"+{saved_here} cubes (verified_blank={hn_saved}, guard_rej={rej_pct:.1f}%) in {time.time()-t_seg:.0f}s "
                f"(total={len(all_regions)}, elapsed={(time.time()-t_start)/60:.1f}m)",
                flush=True,
            )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"\nDONE! Built {count} audited Round 8 cubes in {(time.time()-t_start)/60:.1f} min (0 violations).", flush=True)
    print(f"Guard conflict audit: {json.dumps(guard_audit_totals, indent=2)}", flush=True)
    return all_regions


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Round 8 neighbor-safe direct-recto 3D ink dataset")
    ap.add_argument("--catalog", type=Path, default=Path("manifests/curated_native_v7_catalog.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/shards_v8_clean_c192"))
    ap.add_argument("--ledger", type=Path, default=Path("manifests/training_regions_v8_c192.json"))
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--scale-budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=808)
    ap.add_argument("--max-uv-samples", type=int, default=4096)
    ap.add_argument("--include-paris4-ink3d", action="store_true")
    ap.add_argument("--scrolls", nargs="*", default=None)
    args = ap.parse_args()

    build_round8_dataset(
        catalog_path=args.catalog,
        out_dir=args.out_dir,
        ledger_path=args.ledger,
        crop_size=args.crop_size,
        scale_budget=args.scale_budget,
        workers=args.workers,
        seed=args.seed,
        max_uv_samples=args.max_uv_samples,
        include_paris4_ink3d=args.include_paris4_ink3d,
        only_scrolls=args.scrolls,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
