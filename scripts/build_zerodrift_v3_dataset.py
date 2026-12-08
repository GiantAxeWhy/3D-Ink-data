"""Build Round 3 Zero-Drift Multi-Scroll 8-9.6 um 3D Ink Dataset (`shards_v3_zerodrift_c128`).

Key advantages over Round 1/2:
1. 0.000-voxel cross-scan registration drift: EVERY cube comes from either:
   - Exact same-volume 2.4 um OME-Zarr Pyramid Level 2 (8.86-9.61 um isotropic, tifxyz / 4.0), OR
   - Exact same-volume native 7.91 / 8.64 / 9.362 um OME-Zarr Level 0, OR
   - Exact voxel-aligned PHercParis4 April-2026 3D ink zarr (v3-78k-fullsup L2) + surface-m7-L2.
2. Covers 8 diverse zero-leakage scrolls (including PHercParis4 & PHerc1667 Scroll 1 for the first time!).
3. Runs fail-closed compliance audit (`validate_training_region` + `validate_crop_physical_size`) on EVERY cube
   and flushes `manifests/training_regions_v3_zerodrift.json` incrementally.
4. Supports multi-threaded S3 cube streaming for ~3-4x faster build throughput.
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
    TifXYZSurface,
    load_ink_map_2d,
    load_tifxyz,
    project_2d_ink_to_3d_crop,
)
from ink3d.zarr_io import open_ome_zarr_array, read_subvolume_padded

# Default balanced per-source cube targets (~1,200 total zero-drift cubes across 8 scrolls)
DEFAULT_SOURCE_BUDGETS: dict[tuple[str, str], dict[str, int]] = {
    # TRAIN SCROLLS (6 scrolls, ~960 cubes)
    ("PHercParis4", "20260411134726"): {"max_segs": 12, "cubes_per_seg": 10, "ink3d_cubes": 120},
    ("PHerc1667",   "20251217075048"): {"max_segs": 16, "cubes_per_seg": 10, "ink3d_cubes": 0},
    ("PHerc0139",   "20260102150214"): {"max_segs": 16, "cubes_per_seg": 10, "ink3d_cubes": 0},
    ("PHerc0500P2", "20250526151718"): {"max_segs": 16, "cubes_per_seg": 10, "ink3d_cubes": 0},
    ("PHerc0172",   "20241024131838"): {"max_segs": 18, "cubes_per_seg": 10, "ink3d_cubes": 0},
    ("PHerc0841",   "20260319124803"): {"max_segs":  3, "cubes_per_seg": 10, "ink3d_cubes": 0},
    ("PHerc0841",   "20250821151531"): {"max_segs":  3, "cubes_per_seg": 10, "ink3d_cubes": 0},
    # HELD-OUT VALIDATION SCROLLS (2 completely unseen scrolls, ~240 zero-drift cubes: L2 + native!)
    ("PHerc0009B",  "20250820154339"): {"max_segs":  8, "cubes_per_seg": 10, "ink3d_cubes": 0},
    ("PHerc0009B",  "20250521125136"): {"max_segs":  5, "cubes_per_seg":  8, "ink3d_cubes": 0},
    ("PHerc0814",   "20260309142202"): {"max_segs":  8, "cubes_per_seg": 10, "ink3d_cubes": 0},
    ("PHerc0814",   "20250804134230"): {"max_segs":  5, "cubes_per_seg":  8, "ink3d_cubes": 0},
}


def scale_surface_coords(surface: TifXYZSurface, coord_div: float) -> TifXYZSurface:
    if abs(coord_div - 1.0) < 1e-6:
        return surface
    inv = np.float32(1.0 / coord_div)
    x = surface.x.copy()
    y = surface.y.copy()
    z = surface.z.copy()
    x[surface.valid] *= inv
    y[surface.valid] *= inv
    z[surface.valid] *= inv
    b0, b1 = surface.bbox_xyz
    return TifXYZSurface(
        x=x,
        y=y,
        z=z,
        valid=surface.valid,
        scale_y=surface.scale_y,
        scale_x=surface.scale_x,
        bbox_xyz=(
            (b0[0] / coord_div, b0[1] / coord_div, b0[2] / coord_div),
            (b1[0] / coord_div, b1[1] / coord_div, b1[2] / coord_div),
        ),
        meta=surface.meta,
    )


def flush_ledger(ledger_path: Path, regions: list[dict[str, Any]]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "3.0.0",
        "zero_leakage_policy": "Zero Grand Prize reserved region overlap; strictly same-volume zero-drift sources.",
        "total_cubes": len(regions),
        "regions": regions,
    }
    ledger_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_paris4_direct_ink3d_cubes(
    src: dict[str, Any],
    out_dir: Path,
    seen_cube_ids: set[str],
    *,
    target_cubes: int,
    crop_size: int,
    seed: int,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Sample dense multi-sheet 3D ink cubes directly from PHercParis4 April-2026 ink3d L2 zarr."""
    if target_cubes <= 0 or not src.get("ink3d_zarr_url") or not src.get("surface_m7_url"):
        return []

    scroll_id = src["scroll_id"]
    vid = src["volume_id"]
    eff_px = float(src["effective_pixel_size_um"])
    validate_crop_physical_size((crop_size, crop_size, crop_size), eff_px)

    ct_arr = open_ome_zarr_array(src["ome_zarr_url"], level=int(src["zarr_level"]))
    ink3d_arr = open_ome_zarr_array(src["ink3d_zarr_url"], level=int(src["zarr_level"]))
    surf_arr = open_ome_zarr_array(src["surface_m7_url"], level=0)

    Z, Y, X = (int(v) for v in ct_arr.shape[:3])
    assert tuple(int(v) for v in ink3d_arr.shape[:3]) == (Z, Y, X)
    assert tuple(int(v) for v in surf_arr.shape[:3]) == (Z, Y, X)

    # Use paired segment tifxyz centers as guaranteed interior papyrus anchors (fast, avoids empty air!)
    rng = np.random.default_rng(seed + 999)
    anchors: list[tuple[int, int, int]] = []
    segs = src["paired_segments"]
    step = max(1, len(segs) // 24)
    for seg in segs[::step][:24]:
        try:
            surf = scale_surface_coords(load_tifxyz(seg["tifxyz_url"]), float(src["coord_div"]))
            origs = choose_candidate_origins_from_surface(
                surf.x, surf.y, surf.z, surf.valid, (Z, Y, X), crop_size, max_cubes=14, rng=rng, min_center_dist_frac=0.8
            )
            anchors.extend(origs)
        except Exception:
            continue

    # Deduplicate spatially so cubes are at least 0.75 * crop_size apart
    rng.shuffle(anchors)
    dedup: list[tuple[int, int, int]] = []
    min_d2 = (crop_size * 0.75) ** 2
    for z0, y0, x0 in anchors:
        if all((z0 - az) ** 2 + (y0 - ay) ** 2 + (x0 - ax) ** 2 >= min_d2 for az, ay, ax in dedup):
            dedup.append((z0, y0, x0))
            if len(dedup) >= target_cubes * 2:
                break

    existing_count = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_ink3d_"))
    if existing_count >= target_cubes:
        print(f"  [PHercParis4 direct ink3d] already have {existing_count}/{target_cubes} cubes, skipping.", flush=True)
        return []

    print(f"  [PHercParis4 direct ink3d] streaming up to {target_cubes - existing_count} cubes from {len(dedup)} anchors...", flush=True)

    def _fetch_one(origin: tuple[int, int, int]) -> dict[str, Any] | None:
        z0, y0, x0 = origin
        z1, y1, x1 = z0 + crop_size, y0 + crop_size, x0 + crop_size
        cube_id = f"{scroll_id}_{vid}_ink3d_z{z0}_y{y0}_x{x0}_c{crop_size}"
        if cube_id in seen_cube_ids:
            return None

        reg = TrainingRegion(scroll_id, vid, z0, z1, y0, y1, x0, x1, eff_px, source="ink3d_v3_78k_fullsup_L2")
        validate_training_region(reg)

        ink3d_raw = read_subvolume_padded(ink3d_arr, z0, z1, y0, y1, x0, x1)
        if ink3d_raw.max() <= 1:
            ink3d_raw = (ink3d_raw.astype(np.uint8) * np.uint8(255))
        pos_vox = int((ink3d_raw >= 128).sum())
        if pos_vox < 120:
            return None

        ct_cube = read_subvolume_padded(ct_arr, z0, z1, y0, y1, x0, x1)
        if np.count_nonzero(ct_cube) < ct_cube.size * 0.08:
            return None

        surf_raw = read_subvolume_padded(surf_arr, z0, z1, y0, y1, x0, x1)
        if surf_raw.max() <= 1:
            surf_raw = (surf_raw.astype(np.uint8) * np.uint8(255))
        # Multi-sheet supervision mask: all recto sheets + predicted ink voxels
        ink_mask_u8 = np.where((surf_raw >= 64) | (ink3d_raw >= 64), np.uint8(255), np.uint8(0))
        if int((ink_mask_u8 >= 230).sum()) < 2000:
            return None
        # Off-sheet anti-bleeding guard: interior non-recto papyrus voxels with no ink
        offsheet_u8 = ((surf_raw < 25) & (ct_cube > 15) & (ink3d_raw < 32)).astype(np.uint8)

        shard_path = out_dir / f"{cube_id}.npz"
        np.savez_compressed(
            shard_path,
            ct=ct_cube,
            ink_target=ink3d_raw.astype(np.uint8),
            ink_mask=ink_mask_u8,
            surface_target=surf_raw.astype(np.uint8),
            offsheet_neg_mask=offsheet_u8,
            pixel_size_um=np.float32(eff_px),
        )
        return {
            "cube_id": cube_id,
            "shard_file": shard_path.name,
            "scroll_id": scroll_id,
            "volume_id": vid,
            "segment_id": "ink3d_v3_78k_fullsup",
            "ink_recipe": "ink3d-v3-78k-fullsup-L2",
            "zarr_level": int(src["zarr_level"]),
            "pixel_size_um": eff_px,
            "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
            "supervised_voxels": int((ink_mask_u8 >= 230).sum()),
            "positive_ink_voxels": pos_vox,
        }

    records: list[dict[str, Any]] = []
    need = target_cubes - existing_count
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_one, o) for o in dedup]
        for f in as_completed(futs):
            try:
                rec = f.result()
            except Exception:
                continue
            if rec is not None:
                records.append(rec)
                if len(records) >= need:
                    break
    print(f"  [PHercParis4 direct ink3d] saved {len(records)} dense 3D ink cubes.", flush=True)
    return records


def build_dataset(
    catalog_path: Path,
    out_dir: Path,
    ledger_path: Path,
    *,
    crop_size: int = 128,
    scale_budget: float = 1.0,
    workers: int = 4,
    seed: int = 42,
    only_scrolls: list[str] | None = None,
) -> list[dict[str, Any]]:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    all_regions: list[dict[str, Any]] = []
    seen_cube_ids: set[str] = set()
    if ledger_path.exists():
        old = json.loads(ledger_path.read_text(encoding="utf-8"))
        all_regions = list(old.get("regions", []))
        seen_cube_ids = {r["cube_id"] for r in all_regions}

    only_set = set(only_scrolls) if only_scrolls else None
    t_start = time.time()

    for src in cat["sources"]:
        scroll_id = src["scroll_id"]
        vid = src["volume_id"]
        if only_set and scroll_id not in only_set:
            continue

        budget = DEFAULT_SOURCE_BUDGETS.get((scroll_id, vid), {"max_segs": 8, "cubes_per_seg": 8, "ink3d_cubes": 0})
        max_segs = max(1, int(round(budget["max_segs"] * scale_budget)))
        cubes_per_seg = max(1, int(round(budget["cubes_per_seg"] * scale_budget)))
        ink3d_cubes = int(round(budget.get("ink3d_cubes", 0) * scale_budget))

        zarr_level = int(src["zarr_level"])
        coord_div = float(src["coord_div"])
        eff_px = float(src["effective_pixel_size_um"])
        validate_crop_physical_size((crop_size, crop_size, crop_size), eff_px)

        print(
            f"\n=== [{scroll_id} / {vid} L{zarr_level} @ {eff_px:.3f}um] "
            f"segs={min(max_segs, len(src['paired_segments']))} x {cubes_per_seg} + ink3d={ink3d_cubes} ===",
            flush=True,
        )

        # 1. Optional direct 3D ink zarr (PHercParis4 April-2026)
        if ink3d_cubes > 0:
            i3_recs = build_paris4_direct_ink3d_cubes(
                src, out_dir, seen_cube_ids, target_cubes=ink3d_cubes, crop_size=crop_size, seed=seed, workers=workers
            )
            for r in i3_recs:
                seen_cube_ids.add(r["cube_id"])
                all_regions.append(r)
            if i3_recs:
                flush_ledger(ledger_path, all_regions)

        # 2. Same-volume zero-drift tifxyz + ink pairs (evenly spread across all available segments!)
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

        all_segs = src["paired_segments"]
        if not all_segs:
            continue
        if len(all_segs) > max_segs:
            idx = np.linspace(0, len(all_segs) - 1, max_segs).round().astype(int)
            chosen_segs = [all_segs[i] for i in idx]
        else:
            chosen_segs = all_segs

        stride_uv = 2 if coord_div >= 3.5 else None

        for s_i, seg in enumerate(chosen_segs, start=1):
            seg_id = seg["segment_id"]
            existing_seg = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_{seg_id}_"))
            if existing_seg >= cubes_per_seg:
                continue

            try:
                surface = scale_surface_coords(load_tifxyz(seg["tifxyz_url"]), coord_div)
                ink_2d = load_ink_map_2d(seg["ink_url"])
            except Exception as exc:
                print(f"  Skip {scroll_id}/{seg_id}: {exc}", flush=True)
                continue

            origins = choose_candidate_origins_from_surface(
                surface.x, surface.y, surface.z, surface.valid,
                vol_shape_zyx=vol_shape, crop_size=crop_size,
                max_cubes=cubes_per_seg * 4, rng=rng, min_center_dist_frac=0.65,
            )

            # Pre-project locally on CPU (fast!) to pick ONLY high-signal ink cubes before S3 CT streaming!
            good_jobs: list[tuple[tuple[int, int, int], str, Any]] = []
            for z0, y0, x0 in origins:
                if existing_seg + len(good_jobs) >= cubes_per_seg:
                    break
                cube_id = f"{scroll_id}_{vid}_{seg_id}_z{z0}_y{y0}_x{x0}_c{crop_size}"
                if cube_id in seen_cube_ids:
                    continue
                z1, y1, x1 = z0 + crop_size, y0 + crop_size, x0 + crop_size
                reg = TrainingRegion(scroll_id, vid, z0, z1, y0, y1, x0, x1, eff_px, source=f"{seg_id}:{seg['recipe']}:L{zarr_level}")
                validate_training_region(reg)

                proj = project_2d_ink_to_3d_crop(
                    surface, ink_2d,
                    crop_origin_zyx=(z0, y0, x0),
                    crop_shape_zyx=(crop_size, crop_size, crop_size),
                    ink_slab_half_voxels=1.5,
                    surface_slab_half_voxels=1.0,
                    offsheet_guard_range=(3.0, 5.5),
                    sample_stride_uv=stride_uv,
                )
                if proj.supervised_voxels < 1500:
                    continue
                if proj.positive_ink_voxels < 120:
                    if rng.random() > 0.15:  # Keep 15% clean negative cubes, 85% rich ink cubes!
                        continue
                good_jobs.append(((z0, y0, x0), cube_id, proj))

            def _stream_and_save(job: tuple[tuple[int, int, int], str, Any]) -> dict[str, Any] | None:
                (z0, y0, x0), cube_id, proj = job
                z1, y1, x1 = z0 + crop_size, y0 + crop_size, x0 + crop_size
                ct_cube = read_subvolume_padded(ct_arr, z0, z1, y0, y1, x0, x1)
                if np.count_nonzero(ct_cube) < ct_cube.size * 0.05:
                    return None
                surface_target = proj.surface_target
                if surf_arr is not None:
                    sp = read_subvolume_padded(surf_arr, z0, z1, y0, y1, x0, x1).astype(np.float32)
                    if sp.max() > 1.0:
                        sp /= 255.0
                    surface_target = np.maximum(surface_target, np.clip(sp, 0.0, 1.0))

                shard_path = out_dir / f"{cube_id}.npz"
                np.savez_compressed(
                    shard_path,
                    ct=ct_cube,
                    ink_target=(proj.ink_target * 255.0).round().astype(np.uint8),
                    ink_mask=(proj.ink_mask * 255.0).round().astype(np.uint8),
                    surface_target=(surface_target * 255.0).round().astype(np.uint8),
                    offsheet_neg_mask=proj.offsheet_neg_mask.astype(np.uint8),
                    pixel_size_um=np.float32(eff_px),
                )
                return {
                    "cube_id": cube_id,
                    "shard_file": shard_path.name,
                    "scroll_id": scroll_id,
                    "volume_id": vid,
                    "segment_id": seg_id,
                    "ink_recipe": seg["recipe"],
                    "zarr_level": zarr_level,
                    "pixel_size_um": eff_px,
                    "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
                    "supervised_voxels": int(proj.supervised_voxels),
                    "positive_ink_voxels": int(proj.positive_ink_voxels),
                }

            saved_here = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for fut in as_completed([ex.submit(_stream_and_save, j) for j in good_jobs]):
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        print(f"    cube fetch error: {exc}", flush=True)
                        continue
                    if rec is not None:
                        seen_cube_ids.add(rec["cube_id"])
                        all_regions.append(rec)
                        saved_here += 1

            flush_ledger(ledger_path, all_regions)
            print(
                f"  [{scroll_id} L{zarr_level}] seg {s_i:02d}/{len(chosen_segs):02d} ({seg_id}) -> +{saved_here} cubes "
                f"(total={len(all_regions)}, elapsed={(time.time()-t_start)/60:.1f}m)",
                flush=True,
            )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")
    print(f"\nDONE! Built {count} audited zero-drift cubes in {(time.time()-t_start)/60:.1f} min (0 violations).", flush=True)
    return all_regions


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Round 3 zero-drift 8-scroll 3D ink dataset")
    ap.add_argument("--catalog", type=Path, default=Path("manifests/zerodrift_v3_catalog.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/shards_v3_zerodrift_c128"))
    ap.add_argument("--ledger", type=Path, default=Path("manifests/training_regions_v3_zerodrift.json"))
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--scale-budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scrolls", nargs="*", default=None)
    args = ap.parse_args()

    build_dataset(
        catalog_path=args.catalog,
        out_dir=args.out_dir,
        ledger_path=args.ledger,
        crop_size=args.crop_size,
        scale_budget=args.scale_budget,
        workers=args.workers,
        seed=args.seed,
        only_scrolls=args.scrolls,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
