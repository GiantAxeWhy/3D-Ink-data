"""Build Round 7 Curated Human-Marked + Native 8.64/9.362 um 3D Ink Dataset (`shards_v7_curated_native_c192`).

Key Round 7 upgrades over Round 3-6 datasets:
1. Official curated human-marked binary strokes (`ink-labels/20260918` `inklabels.zarr` +
   explicit `supervision.zarr`) across 7 non-GP scrolls, including native 9.362 um `PHerc0139`!
2. True native 8.640 um (`PHerc0343P`, `PHerc0343`) and 9.366 um (`PHerc0841`) ESRF volumes
   supervised by Nov-2026 dual-reader consensus (`reader-v4` + `argus-v3`, disagreements masked!).
3. Zero physical leakage: excludes ALL 13 GP scrolls + PHerc1203 sibling AND excludes segment
   `20260115000000` (`w044`) from BOTH native and L2 `PHerc0139` training (`split == "val_transfer"`).
4. Fixed center-inclusive normal projection (`ink_slab_half_voxels=1.0`, `[-1, -0.5, 0, 0.5, 1]`),
   validity-aware grid normals, explicit `surface_mask` & `is_curated` saved in every `.npz`,
   and ~25% confirmed clean-blank papyrus hard negatives to sharpen fiber rejection!
5. Locked multi-domain held-out validation cubes across `PHerc0009B` (native 8.64 + curated L2),
   `PHerc0814` (native 9.362 + curated L2), and blind `PHerc0306B` (native 8.64).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests

from ink3d.compliance import (
    TrainingRegion,
    audit_ledger_file,
    validate_crop_physical_size,
    validate_training_region,
)
from ink3d.dataset_builder import choose_candidate_origins_from_surface
from ink3d.tifxyz_projector import (
    TifXYZSurface,
    load_curated_ink_label_2d,
    load_dual_reader_consensus_2d,
    load_ink_map_2d,
    load_tifxyz,
    project_2d_ink_to_3d_crop,
)
from ink3d.zarr_io import open_ome_zarr_array, read_subvolume_padded

# Balanced ~1,870-cube Round 7 budget (~1,590 train: ~43% native, ~62% curated; ~280 multi-domain val)
ROUND7_SOURCE_BUDGETS: dict[tuple[str, str], dict[str, Any]] = {
    # === TRAIN: NATIVE 9.362 / 9.366 / 8.640 / 7.910 um ===
    ("PHerc0139",   "20250728140407"): {"target_total": 200, "max_segs": 4, "cubes_per_seg": 55, "ink3d_cubes": 0,   "min_dist_frac": 0.35},
    ("PHerc0841",   "20250821151531"): {"target_total": 120, "max_segs": 3, "cubes_per_seg": 45, "ink3d_cubes": 0,   "min_dist_frac": 0.45},
    ("PHerc0343P",  "20250521134555"): {"target_total": 200, "max_segs": 8, "cubes_per_seg": 28, "ink3d_cubes": 0,   "min_dist_frac": 0.50},
    ("PHerc0343",   "20250521140437"): {"target_total":  40, "max_segs": 1, "cubes_per_seg": 40, "ink3d_cubes": 0,   "min_dist_frac": 0.45},
    ("PHerc0172",   "20241024131838"): {"target_total": 130, "max_segs": 8, "cubes_per_seg": 18, "ink3d_cubes": 0,   "min_dist_frac": 0.55},
    # === TRAIN: CURATED HUMAN-MARKED L2 + DENSE PARIS4 ===
    ("PHercParis4", "20260411134726"): {"target_total": 320, "max_segs": 8, "cubes_per_seg": 26, "ink3d_cubes": 120, "min_dist_frac": 0.55},
    ("PHerc1667",   "20251217075048"): {"target_total": 200, "max_segs": 6, "cubes_per_seg": 36, "ink3d_cubes": 0,   "min_dist_frac": 0.50},
    ("PHerc0139",   "20260102150214"): {"target_total": 180, "max_segs": 7, "cubes_per_seg": 28, "ink3d_cubes": 0,   "min_dist_frac": 0.50},
    ("PHerc0841",   "20260319124803"): {"target_total": 110, "max_segs": 3, "cubes_per_seg": 38, "ink3d_cubes": 0,   "min_dist_frac": 0.50},
    ("PHerc0500P2", "20250526151718"): {"target_total":  90, "max_segs": 1, "cubes_per_seg": 90, "ink3d_cubes": 0,   "min_dist_frac": 0.45},
    # === HELD-OUT VALIDATION (3 completely unseen scrolls across native 8.64/9.36 + curated L2) ===
    ("PHerc0009B",  "20250521125136"): {"target_total":  80, "max_segs": 5, "cubes_per_seg": 16, "ink3d_cubes": 0,   "min_dist_frac": 0.55},
    ("PHerc0814",   "20250804134230"): {"target_total":  80, "max_segs": 5, "cubes_per_seg": 16, "ink3d_cubes": 0,   "min_dist_frac": 0.55},
    ("PHerc0306B",  "20250521133212"): {"target_total":  24, "max_segs": 1, "cubes_per_seg": 24, "ink3d_cubes": 0,   "min_dist_frac": 0.45},
    ("PHerc0009B",  "20250820154339"): {"target_total":  48, "max_segs": 1, "cubes_per_seg": 48, "ink3d_cubes": 0,   "min_dist_frac": 0.45},
    ("PHerc0814",   "20260309142202"): {"target_total":  48, "max_segs": 1, "cubes_per_seg": 48, "ink3d_cubes": 0,   "min_dist_frac": 0.40},
}

_SHARD_RE = re.compile(r"^([^_]+)_([^_]+)_(.+)_z(\d+)_y(\d+)_x(\d+)_c(\d+)\.npz$")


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


def supervised_grid_mask(
    surface: TifXYZSurface,
    ink_shape_hw: tuple[int, int],
    sup_2d: np.ndarray | None,
) -> np.ndarray:
    """Restrict candidate surface grid cells to cells overlapping `sup_2d > 0`."""
    if sup_2d is None:
        return surface.valid
    Hg, Wg = surface.valid.shape
    H_ink, W_ink = ink_shape_hw
    eff_sy = (Hg - 1) / max(1.0, float(H_ink - 1))
    eff_sx = (Wg - 1) / max(1.0, float(W_ink - 1))
    sy = surface.scale_y if abs(surface.scale_y - eff_sy) / max(eff_sy, 1e-6) < 0.05 else eff_sy
    sx = surface.scale_x if abs(surface.scale_x - eff_sx) / max(eff_sx, 1e-6) < 0.05 else eff_sx

    # Subsample sup_2d coarsely to mark every grid cell that contains supervised pixels
    step_y = max(1, int(round(0.5 / max(sy, 1e-6))))
    step_x = max(1, int(round(0.5 / max(sx, 1e-6))))
    sup_sub = sup_2d[::step_y, ::step_x]
    sv, su = np.nonzero(sup_sub)
    if sv.size == 0:
        return np.zeros_like(surface.valid)
    gy = np.clip(np.rint(sv.astype(np.float32) * step_y * sy).astype(np.int32), 0, Hg - 1)
    gx = np.clip(np.rint(su.astype(np.float32) * step_x * sx).astype(np.int32), 0, Wg - 1)
    mask = np.zeros_like(surface.valid)
    mask[gy, gx] = True
    return surface.valid & mask


def flush_ledger(ledger_path: Path, regions: list[dict[str, Any]]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "7.0.0",
        "zero_leakage_policy": (
            "Zero Grand Prize reserved region overlap; strictly non-GP scrolls; active non-superseded "
            "tifxyz meshes; curated human-marked ink-labels/20260918 + native 8.640/9.362 um dual-reader "
            "consensus; w044 (20260115000000) excluded from both native and L2 PHerc0139 training."
        ),
        "total_cubes": len(regions),
        "regions": regions,
    }
    ledger_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def reconcile_ledger_with_disk(
    out_dir: Path,
    ledger_path: Path,
    sources: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]]:
    by_sv = {(s["scroll_id"], s["volume_id"]): s for s in sources}
    regions: list[dict[str, Any]] = []
    seen: set[str] = set()
    if ledger_path.exists():
        old = json.loads(ledger_path.read_text(encoding="utf-8"))
        for r in old.get("regions", []):
            cid = r.get("cube_id", "")
            if cid and cid not in seen and (out_dir / f"{cid}.npz").exists():
                seen.add(cid)
                regions.append(r)

    added = 0
    for npz in sorted(out_dir.glob("*.npz")):
        cid = npz.stem
        if cid in seen:
            continue
        m = _SHARD_RE.match(npz.name)
        if not m:
            continue
        sid, vid, seg_id, z0s, y0s, x0s, cs = m.groups()
        z0, y0, x0, c = int(z0s), int(y0s), int(x0s), int(cs)
        src = by_sv.get((sid, vid), {})
        eff_px = float(src.get("effective_pixel_size_um", 9.6))
        zarr_level = int(src.get("zarr_level", 2 if eff_px > 9.4 else 0))
        domain = str(src.get("domain", "unknown"))
        split = str(src.get("split", "train"))
        label_kind = "ink3d" if seg_id == "ink3d" else str(src.get("mode", "unknown"))
        recipe = "ink3d-v3-78k-fullsup-L2" if seg_id == "ink3d" else domain
        reg = TrainingRegion(sid, vid, z0, z0 + c, y0, y0 + c, x0, x0 + c, eff_px, source=f"{seg_id}:{recipe}")
        validate_training_region(reg)
        regions.append(
            {
                "cube_id": cid,
                "shard_file": npz.name,
                "scroll_id": sid,
                "volume_id": vid,
                "segment_id": seg_id,
                "domain": domain,
                "split": split,
                "label_kind": label_kind,
                "ink_recipe": recipe,
                "zarr_level": zarr_level,
                "pixel_size_um": eff_px,
                "z0": z0, "z1": z0 + c, "y0": y0, "y1": y0 + c, "x0": x0, "x1": x0 + c,
            }
        )
        seen.add(cid)
        added += 1

    if added > 0:
        print(f"Reconciled {added} on-disk shards into Round 7 ledger (total={len(regions)}).", flush=True)
        flush_ledger(ledger_path, regions)
    return regions, seen


def pick_segments_for_source(
    segments: list[dict[str, Any]],
    max_segs: int,
    max_mb: float = 180.0,
) -> list[dict[str, Any]]:
    """Select active segments (excluding `val_transfer`), ranking TIFFs by compact Content-Length."""
    eligible = [s for s in segments if s.get("split") != "val_transfer"]
    if not eligible:
        return []
    if eligible[0].get("label_kind") == "curated_zarr":
        # Curated Zarr segments are fast compressed binary arrays — prioritize largest supervised_px!
        ordered = sorted(eligible, key=lambda s: int(s.get("supervised_px", 0)), reverse=True)
        return ordered[:max_segs]
    if len(eligible) <= max_segs:
        return eligible

    def _head_size(seg: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        try:
            r = requests.head(seg["ink_url"], timeout=12, allow_redirects=True)
            mb = int(r.headers.get("Content-Length", "0")) / (1024.0 * 1024.0)
            return mb, seg
        except Exception:
            return 9999.0, seg

    sized: list[tuple[float, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_head_size, eligible):
            sized.append(res)

    sweet = [(mb, s) for mb, s in sized if 2.0 <= mb <= max_mb]
    if len(sweet) >= max_segs:
        sweet.sort(key=lambda x: x[0])
        chosen = sweet[:max_segs]
    else:
        sized.sort(key=lambda x: (x[0] < 1.0, x[0]))
        chosen = sized[:max_segs]
    mb_list = [round(mb, 1) for mb, _ in chosen]
    print(f"  Selected {len(chosen)} compact TIFF segments (MB={mb_list})", flush=True)
    return [s for _, s in chosen]


def build_paris4_direct_ink3d_cubes(
    src: dict[str, Any],
    out_dir: Path,
    seen_cube_ids: set[str],
    *,
    target_cubes: int,
    crop_size: int,
    seed: int,
    workers: int = 6,
) -> list[dict[str, Any]]:
    if target_cubes <= 0 or not src.get("ink3d_zarr_url") or not src.get("surface_m7_url"):
        return []

    scroll_id = src["scroll_id"]
    vid = src["volume_id"]
    domain = str(src["domain"])
    existing_count = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_ink3d_"))
    if existing_count >= target_cubes:
        print(f"  [PHercParis4 direct ink3d] already have {existing_count}/{target_cubes} cubes, skipping.", flush=True)
        return []

    eff_px = float(src["effective_pixel_size_um"])
    validate_crop_physical_size((crop_size, crop_size, crop_size), eff_px)

    ct_arr = open_ome_zarr_array(src["ome_zarr_url"], level=int(src["zarr_level"]))
    ink3d_arr = open_ome_zarr_array(src["ink3d_zarr_url"], level=int(src["zarr_level"]))
    surf_arr = open_ome_zarr_array(src["surface_m7_url"], level=0)
    Z, Y, X = (int(v) for v in ct_arr.shape[:3])

    rng = np.random.default_rng(seed + 999)
    anchors: list[tuple[int, int, int]] = []
    for seg in src["paired_segments"]:
        try:
            surf = scale_surface_coords(load_tifxyz(seg["tifxyz_url"]), float(src["coord_div"]))
            anchors.extend(
                choose_candidate_origins_from_surface(
                    surf.x, surf.y, surf.z, surf.valid, (Z, Y, X), crop_size, max_cubes=28, rng=rng, min_center_dist_frac=0.70
                )
            )
        except Exception:
            continue

    rng.shuffle(anchors)
    dedup: list[tuple[int, int, int]] = []
    min_d2 = (crop_size * 0.65) ** 2
    for z0, y0, x0 in anchors:
        if all((z0 - az) ** 2 + (y0 - ay) ** 2 + (x0 - ax) ** 2 >= min_d2 for az, ay, ax in dedup):
            dedup.append((z0, y0, x0))
            if len(dedup) >= target_cubes * 2:
                break

    def _fetch_one(origin: tuple[int, int, int]) -> dict[str, Any] | None:
        z0, y0, x0 = origin
        z1, y1, x1 = z0 + crop_size, y0 + crop_size, x0 + crop_size
        cube_id = f"{scroll_id}_{vid}_ink3d_z{z0}_y{y0}_x{x0}_c{crop_size}"
        if cube_id in seen_cube_ids:
            return None
        validate_training_region(TrainingRegion(scroll_id, vid, z0, z1, y0, y1, x0, x1, eff_px, source="ink3d_v3_78k_fullsup_L2"))
        ink3d_raw = read_subvolume_padded(ink3d_arr, z0, z1, y0, y1, x0, x1)
        if ink3d_raw.max() <= 1:
            ink3d_raw = ink3d_raw.astype(np.uint8) * np.uint8(255)
        pos_vox = int((ink3d_raw >= 128).sum())
        if pos_vox < 120:
            return None
        ct_cube = read_subvolume_padded(ct_arr, z0, z1, y0, y1, x0, x1)
        if np.count_nonzero(ct_cube) < ct_cube.size * 0.08:
            return None
        surf_raw = read_subvolume_padded(surf_arr, z0, z1, y0, y1, x0, x1)
        if surf_raw.max() <= 1:
            surf_raw = surf_raw.astype(np.uint8) * np.uint8(255)
        ink_mask_u8 = np.where((surf_raw >= 64) | (ink3d_raw >= 64), np.uint8(255), np.uint8(0))
        if int((ink_mask_u8 >= 230).sum()) < 2000:
            return None
        offsheet_u8 = ((surf_raw < 25) & (ct_cube > 15) & (ink3d_raw < 32)).astype(np.uint8)
        surf_mask_u8 = np.full(ct_cube.shape, 255, dtype=np.uint8)
        shard_path = out_dir / f"{cube_id}.npz"
        np.savez_compressed(
            shard_path,
            ct=ct_cube,
            ink_target=ink3d_raw.astype(np.uint8),
            ink_mask=ink_mask_u8,
            surface_target=surf_raw.astype(np.uint8),
            surface_mask=surf_mask_u8,
            offsheet_neg_mask=offsheet_u8,
            is_curated=np.bool_(False),
            pixel_size_um=np.float32(eff_px),
        )
        return {
            "cube_id": cube_id,
            "shard_file": shard_path.name,
            "scroll_id": scroll_id,
            "volume_id": vid,
            "segment_id": "ink3d",
            "domain": domain,
            "split": "train",
            "label_kind": "ink3d",
            "ink_recipe": "ink3d-v3-78k-fullsup-L2",
            "zarr_level": int(src["zarr_level"]),
            "pixel_size_um": eff_px,
            "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
            "supervised_voxels": int((ink_mask_u8 >= 230).sum()),
            "positive_ink_voxels": pos_vox,
            "is_hard_negative": False,
        }

    records: list[dict[str, Any]] = []
    need = target_cubes - existing_count
    batch_size = max(workers * 2, 8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i in range(0, len(dedup), batch_size):
            if len(records) >= need:
                break
            chunk = dedup[i : i + min(batch_size, (need - len(records)) * 2)]
            for f in as_completed([ex.submit(_fetch_one, o) for o in chunk]):
                try:
                    rec = f.result()
                except Exception:
                    continue
                if rec is not None:
                    records.append(rec)
    print(f"  [PHercParis4 direct ink3d] saved {len(records)} dense 3D ink cubes.", flush=True)
    return records


def build_round7_dataset(
    catalog_path: Path,
    out_dir: Path,
    ledger_path: Path,
    *,
    crop_size: int = 192,
    scale_budget: float = 1.0,
    workers: int = 10,
    seed: int = 307,
    only_scrolls: list[str] | None = None,
) -> list[dict[str, Any]]:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    all_regions, seen_cube_ids = reconcile_ledger_with_disk(out_dir, ledger_path, cat["sources"])
    only_set = set(only_scrolls) if only_scrolls else None
    t_start = time.time()

    for src in cat["sources"]:
        scroll_id = src["scroll_id"]
        vid = src["volume_id"]
        domain = str(src["domain"])
        split = str(src["split"])
        if only_set and scroll_id not in only_set:
            continue

        budget = ROUND7_SOURCE_BUDGETS.get(
            (scroll_id, vid),
            {"target_total": 80, "max_segs": 4, "cubes_per_seg": 20, "ink3d_cubes": 0, "min_dist_frac": 0.50},
        )
        target_total = max(1, int(round(budget["target_total"] * scale_budget)))
        max_segs = max(1, int(budget["max_segs"]))
        cubes_per_seg = max(1, int(round(budget["cubes_per_seg"] * scale_budget)))
        ink3d_cubes = int(round(budget.get("ink3d_cubes", 0) * scale_budget))
        min_dist_frac = float(budget.get("min_dist_frac", 0.50))

        existing_for_src = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_"))
        if existing_for_src >= target_total:
            print(f"\n=== [{scroll_id} / {vid} | {domain}] ALREADY COMPLETE ({existing_for_src}/{target_total}), skipping ===", flush=True)
            continue

        zarr_level = int(src["zarr_level"])
        coord_div = float(src["coord_div"])
        eff_px = float(src["effective_pixel_size_um"])
        validate_crop_physical_size((crop_size, crop_size, crop_size), eff_px)

        print(
            f"\n=== [{scroll_id} / {vid} | {domain} | L{zarr_level} @ {eff_px:.3f}um] "
            f"have={existing_for_src} target={target_total} ===",
            flush=True,
        )

        if ink3d_cubes > 0:
            i3_recs = build_paris4_direct_ink3d_cubes(
                src, out_dir, seen_cube_ids, target_cubes=ink3d_cubes, crop_size=crop_size, seed=seed, workers=workers
            )
            for r in i3_recs:
                seen_cube_ids.add(r["cube_id"])
                all_regions.append(r)
            if i3_recs:
                flush_ledger(ledger_path, all_regions)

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

        for s_i, seg in enumerate(chosen_segs, start=1):
            cur_for_src = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_"))
            if cur_for_src >= target_total:
                break

            seg_id = seg["segment_id"]
            label_kind = str(seg.get("label_kind", "teacher_tif"))
            is_curated = label_kind == "curated_zarr"
            existing_seg = sum(1 for cid in seen_cube_ids if cid.startswith(f"{scroll_id}_{vid}_{seg_id}_"))
            if existing_seg >= cubes_per_seg:
                continue

            t_seg = time.time()
            try:
                surface = scale_surface_coords(load_tifxyz(seg["tifxyz_url"]), coord_div)
                sup_2d: np.ndarray | None = None
                if is_curated:
                    # On L2 2.4um curated segments, downsample=2 gives 4.8um (2x2 Nyquist oversampling per 9.6um vox)
                    # while keeping peak RAM <= 150 MB even on 500M-px Scroll 1 segments!
                    ds_cur = 2 if coord_div >= 3.5 else 1
                    ink_2d, sup_2d = load_curated_ink_label_2d(
                        seg["ink_url"], seg.get("supervision_url"), downsample=ds_cur
                    )
                    eff_stride_uv = 1
                elif label_kind == "dual_reader_tif" and seg.get("ink_url_secondary"):
                    ink_2d, sup_2d = load_dual_reader_consensus_2d(seg["ink_url"], seg["ink_url_secondary"])
                    eff_stride_uv = stride_uv
                else:
                    ink_2d = load_ink_map_2d(seg["ink_url"])
                    eff_stride_uv = stride_uv
            except Exception as exc:
                print(f"  Skip {scroll_id}/{seg_id}: {exc}", flush=True)
                continue

            need_here = min(cubes_per_seg - existing_seg, target_total - cur_for_src)
            cand_valid = supervised_grid_mask(surface, ink_2d.shape[:2], sup_2d)
            if not np.any(cand_valid):
                cand_valid = surface.valid
            origins = choose_candidate_origins_from_surface(
                surface.x,
                surface.y,
                surface.z,
                cand_valid,
                vol_shape_zyx=vol_shape,
                crop_size=crop_size,
                max_cubes=max(need_here * 5, 32),
                rng=rng,
                min_center_dist_frac=min_dist_frac,
            )

            # Retain ~25% confirmed clean-blank papyrus hard negatives (supervised_voxels >= 4000, positive < 80)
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
                    ink_slab_half_voxels=1.0,
                    surface_slab_half_voxels=1.0,
                    offsheet_guard_range=(3.0, 5.5),
                    sample_stride_uv=eff_stride_uv,
                )
                if proj.supervised_voxels < 1500:
                    continue
                is_hard_neg = proj.positive_ink_voxels < 80
                if is_hard_neg:
                    # Keep confirmed clean-blank papyrus sheets with strong supervision up to ~25% cap
                    if proj.supervised_voxels < 4000 or hard_neg_kept >= max_hard_neg:
                        continue
                    hard_neg_kept += 1
                good_jobs.append(((z0, y0, x0), cube_id, proj, is_hard_neg))

            def _stream_and_save(job: tuple[tuple[int, int, int], str, Any, bool]) -> dict[str, Any] | None:
                (z0, y0, x0), cube_id, proj, is_hard_neg = job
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
                    # Whole-volume surface-m7 labels all sheets -> supervise surface everywhere!
                    surface_mask_u8 = np.full(ct_cube.shape, 255, dtype=np.uint8)
                else:
                    # Single-sheet tifxyz only -> supervise surface ONLY on the known sheet + guard band!
                    sm_bool = (proj.surface_target > 0.5) | (proj.ink_mask > 0.05) | (proj.offsheet_neg_mask > 0.5)
                    surface_mask_u8 = np.where(sm_bool, np.uint8(255), np.uint8(0))

                shard_path = out_dir / f"{cube_id}.npz"
                np.savez_compressed(
                    shard_path,
                    ct=ct_cube,
                    ink_target=(proj.ink_target * 255.0).round().astype(np.uint8),
                    ink_mask=(proj.ink_mask * 255.0).round().astype(np.uint8),
                    surface_target=(surface_target * 255.0).round().astype(np.uint8),
                    surface_mask=surface_mask_u8,
                    offsheet_neg_mask=proj.offsheet_neg_mask.astype(np.uint8),
                    is_curated=np.bool_(is_curated),
                    pixel_size_um=np.float32(eff_px),
                )
                return {
                    "cube_id": cube_id,
                    "shard_file": shard_path.name,
                    "scroll_id": scroll_id,
                    "volume_id": vid,
                    "segment_id": seg_id,
                    "domain": domain,
                    "split": split,
                    "label_kind": label_kind,
                    "ink_recipe": seg["recipe"],
                    "zarr_level": zarr_level,
                    "pixel_size_um": eff_px,
                    "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
                    "supervised_voxels": int(proj.supervised_voxels),
                    "positive_ink_voxels": int(proj.positive_ink_voxels),
                    "is_hard_negative": bool(is_hard_neg),
                }

            saved_here = 0
            hn_saved = 0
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
                        if rec["is_hard_negative"]:
                            hn_saved += 1

            flush_ledger(ledger_path, all_regions)
            print(
                f"  [{scroll_id} | {domain}] seg {s_i:02d}/{len(chosen_segs):02d} ({seg_id}, {label_kind}) -> "
                f"+{saved_here} cubes (hard_neg={hn_saved}) in {time.time()-t_seg:.0f}s "
                f"(total={len(all_regions)}, elapsed={(time.time()-t_start)/60:.1f}m)",
                flush=True,
            )

    all_regions, _ = reconcile_ledger_with_disk(out_dir, ledger_path, cat["sources"])
    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Compliance audit FAILED: {violations[:3]}")

    dom_summary: dict[str, int] = {}
    for r in all_regions:
        d = str(r.get("domain", "unknown"))
        dom_summary[d] = dom_summary.get(d, 0) + 1
    print(f"\nDONE! Built {count} audited Round 7 cubes in {(time.time()-t_start)/60:.1f} min (0 violations).", flush=True)
    print(f"Domain breakdown: {json.dumps(dom_summary, indent=2)}", flush=True)
    return all_regions


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Round 7 curated human-marked + native 8.64/9.362 um dataset")
    ap.add_argument("--catalog", type=Path, default=Path("manifests/curated_native_v7_catalog.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/shards_v7_curated_native_c192"))
    ap.add_argument("--ledger", type=Path, default=Path("manifests/training_regions_v7_c192.json"))
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--scale-budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=307)
    ap.add_argument("--scrolls", nargs="*", default=None)
    args = ap.parse_args()

    build_round7_dataset(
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
