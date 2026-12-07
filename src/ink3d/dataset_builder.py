"""Build rule-compliant, coordinate-logged 3D ink training cubes from Vesuvius Open Data.

For every sampled 3D cube:
1. Enforces `compliance.validate_training_region` (zero reserved-region overlap).
2. Enforces `compliance.validate_crop_physical_size` (<= 2.5 mm per side).
3. Streams only the needed CT chunk from S3 OME-Zarr (and optional `surface-prediction-zarr`).
4. Projects vetted 2D ink maps through native 8-9.4 um `tifxyz` into sharp sheet-localized 3D
   ink + recto surface + off-sheet anti-bleeding targets.
5. Saves compact compressed `.npz` shards and writes exact coordinates to
   `manifests/training_regions_used.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from ink3d.compliance import (
    TrainingRegion,
    audit_ledger_file,
    validate_crop_physical_size,
    validate_training_region,
)
from ink3d.tifxyz_projector import load_ink_map_2d, load_tifxyz, project_2d_ink_to_3d_crop
from ink3d.zarr_io import open_ome_zarr_array, read_subvolume_padded


def choose_candidate_origins_from_surface(
    surface_x: np.ndarray,
    surface_y: np.ndarray,
    surface_z: np.ndarray,
    valid: np.ndarray,
    vol_shape_zyx: tuple[int, int, int],
    crop_size: int,
    max_cubes: int,
    rng: np.random.Generator,
    min_center_dist_frac: float = 0.65,
) -> list[tuple[int, int, int]]:
    """Sample spatially diverse 3D cube origins centered on valid `tifxyz` surface points."""
    Z, Y, X = vol_shape_zyx
    vz = surface_z[valid]
    vy = surface_y[valid]
    vx = surface_x[valid]
    if vz.size == 0:
        return []

    half = crop_size // 2
    in_bounds = (
        (vz >= half) & (vz <= Z - crop_size + half)
        & (vy >= half) & (vy <= Y - crop_size + half)
        & (vx >= half) & (vx <= X - crop_size + half)
    )
    vz, vy, vx = vz[in_bounds], vy[in_bounds], vx[in_bounds]
    if vz.size == 0:
        return []

    order = rng.permutation(vz.size)
    min_dist_sq = (crop_size * min_center_dist_frac) ** 2
    chosen_centers: list[tuple[float, float, float]] = []
    origins: list[tuple[int, int, int]] = []

    for idx in order:
        cz, cy, cx = float(vz[idx]), float(vy[idx]), float(vx[idx])
        if all((cz - oz) ** 2 + (cy - oy) ** 2 + (cx - ox) ** 2 >= min_dist_sq for oz, oy, ox in chosen_centers):
            z0 = int(np.clip(round(cz - half), 0, Z - crop_size))
            y0 = int(np.clip(round(cy - half), 0, Y - crop_size))
            x0 = int(np.clip(round(cx - half), 0, X - crop_size))
            chosen_centers.append((cz, cy, cx))
            origins.append((z0, y0, x0))
            if len(origins) >= max_cubes:
                break
    return origins


def build_dataset_from_catalog(
    catalog_path: Path,
    out_dir: Path,
    ledger_path: Path,
    *,
    scroll_ids: list[str] | None = None,
    crop_size: int = 128,
    max_segments_per_scroll: int = 8,
    cubes_per_segment: int = 12,
    min_supervised_voxels: int = 1500,
    min_positive_ink_voxels: int = 64,
    keep_negative_cube_prob: float = 0.25,
    ink_slab_half_voxels: float = 1.5,
    seed: int = 42,
    use_surface_prediction_fusion: bool = True,
) -> list[dict[str, Any]]:
    """Stream paired segments from `training_catalog.json` and save verified 3D `.npz` cubes."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Load existing ledger if resuming
    existing_regions: list[dict[str, Any]] = []
    seen_cube_ids: set[str] = set()
    if ledger_path.exists():
        existing_data = json.loads(ledger_path.read_text(encoding="utf-8"))
        existing_regions = list(existing_data.get("regions", []))
        seen_cube_ids = {r.get("cube_id", "") for r in existing_regions}

    new_regions: list[dict[str, Any]] = []
    selected = set(scroll_ids) if scroll_ids else None

    for scroll in catalog["scrolls"]:
        scroll_id = scroll["scroll_id"]
        if selected and scroll_id not in selected:
            continue
        if not scroll["paired_segments"]:
            continue

        vols_by_id = {v["volume_id"]: v for v in scroll["volumes"]}
        segments = scroll["paired_segments"][:max_segments_per_scroll]
        print(f"\n[{scroll_id}] Processing up to {len(segments)} paired segments...")

        opened_ct: dict[str, Any] = {}
        opened_surf: dict[str, Any] = {}

        for seg in tqdm(segments, desc=f"{scroll_id} segments"):
            seg_id = seg["segment_id"]
            # Prefer a mapping whose target volume is native 7.9-9.5 um and has known shape
            mapping = None
            for m in seg["tifxyz_mappings"]:
                vinfo = vols_by_id.get(m["target_volume_id"])
                if vinfo and 7.5 <= float(vinfo["pixel_size_um"]) <= 10.0:
                    mapping = m
                    break
            if mapping is None:
                continue

            vid = mapping["target_volume_id"]
            vinfo = vols_by_id[vid]
            pixel_um = float(vinfo["pixel_size_um"])
            validate_crop_physical_size((crop_size, crop_size, crop_size), pixel_um)

            if vid not in opened_ct:
                opened_ct[vid] = open_ome_zarr_array(vinfo["ome_zarr_url"], level=0)
                if use_surface_prediction_fusion and vinfo.get("surface_prediction_urls"):
                    try:
                        opened_surf[vid] = open_ome_zarr_array(vinfo["surface_prediction_urls"][0], level=0)
                    except Exception:
                        opened_surf[vid] = None
                else:
                    opened_surf[vid] = None

            ct_arr = opened_ct[vid]
            surf_arr = opened_surf[vid]
            vol_shape = tuple(int(x) for x in ct_arr.shape[:3])

            ink_choice = seg["vetted_ink_maps"][0]
            try:
                surface = load_tifxyz(mapping["tifxyz_url"])
                ink_2d = load_ink_map_2d(ink_choice["ink_url"])
            except Exception as exc:
                print(f"  Skipping {scroll_id}/{seg_id} due to fetch error: {exc}")
                continue

            origins = choose_candidate_origins_from_surface(
                surface.x,
                surface.y,
                surface.z,
                surface.valid,
                vol_shape_zyx=vol_shape,
                crop_size=crop_size,
                max_cubes=cubes_per_segment * 3,
                rng=rng,
            )

            saved_for_seg = 0
            for z0, y0, x0 in origins:
                if saved_for_seg >= cubes_per_segment:
                    break

                z1, y1, x1 = z0 + crop_size, y0 + crop_size, x0 + crop_size
                cube_id = f"{scroll_id}_{vid}_{seg_id}_z{z0}_y{y0}_x{x0}_c{crop_size}"
                if cube_id in seen_cube_ids:
                    saved_for_seg += 1
                    continue

                # Hard fail-closed compliance check BEFORE touching CT data
                region_obj = TrainingRegion(
                    scroll_id=scroll_id,
                    volume_id=vid,
                    z0=z0,
                    z1=z1,
                    y0=y0,
                    y1=y1,
                    x0=x0,
                    x1=x1,
                    pixel_size_um=pixel_um,
                    source=f"{seg_id}:{ink_choice['recipe']}",
                )
                validate_training_region(region_obj)

                proj = project_2d_ink_to_3d_crop(
                    surface,
                    ink_2d,
                    crop_origin_zyx=(z0, y0, x0),
                    crop_shape_zyx=(crop_size, crop_size, crop_size),
                    ink_slab_half_voxels=ink_slab_half_voxels,
                )
                if proj.supervised_voxels < min_supervised_voxels:
                    continue
                if proj.positive_ink_voxels < min_positive_ink_voxels:
                    if rng.random() > keep_negative_cube_prob:
                        continue

                ct_cube = read_subvolume_padded(ct_arr, z0, z1, y0, y1, x0, x1)
                if np.count_nonzero(ct_cube) < ct_cube.size * 0.05:
                    continue

                surface_target = proj.surface_target
                if surf_arr is not None and tuple(int(x) for x in surf_arr.shape[:3]) == vol_shape:
                    surf_pred = read_subvolume_padded(surf_arr, z0, z1, y0, y1, x0, x1).astype(np.float32)
                    if surf_pred.max() > 1.0:
                        surf_pred /= 255.0
                    # Fuse whole-volume recto prediction (all wraps in cube) with exact tifxyz recto
                    surface_target = np.maximum(surface_target, np.clip(surf_pred, 0.0, 1.0))

                shard_path = out_dir / f"{cube_id}.npz"
                np.savez_compressed(
                    shard_path,
                    ct=ct_cube,
                    ink_target=(proj.ink_target * 255.0).round().astype(np.uint8),
                    ink_mask=(proj.ink_mask * 255.0).round().astype(np.uint8),
                    surface_target=(surface_target * 255.0).round().astype(np.uint8),
                    offsheet_neg_mask=proj.offsheet_neg_mask.astype(np.uint8),
                    pixel_size_um=np.float32(pixel_um),
                )

                record = {
                    "cube_id": cube_id,
                    "shard_file": shard_path.name,
                    "scroll_id": scroll_id,
                    "volume_id": vid,
                    "segment_id": seg_id,
                    "ink_recipe": ink_choice["recipe"],
                    "pixel_size_um": pixel_um,
                    "z0": z0,
                    "z1": z1,
                    "y0": y0,
                    "y1": y1,
                    "x0": x0,
                    "x1": x1,
                    "supervised_voxels": proj.supervised_voxels,
                    "positive_ink_voxels": proj.positive_ink_voxels,
                    "source": f"{seg_id}:{ink_choice['recipe']}",
                }
                existing_regions.append(record)
                new_regions.append(record)
                seen_cube_ids.add(cube_id)
                saved_for_seg += 1

            # Flush coordinate ledger incrementally after every segment so long runs are crash-safe
            ledger_payload = {
                "schema_version": "1.0.0",
                "description": (
                    "Exact coordinate ledger of every 3D volume region used during dataset generation "
                    "and model training. Audited against manifests/reserved_regions.json via ink3d-audit."
                ),
                "total_cubes": len(existing_regions),
                "regions": existing_regions,
            }
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(json.dumps(ledger_payload, indent=2) + "\n", encoding="utf-8")

    ledger_payload = {
        "schema_version": "1.0.0",
        "description": (
            "Exact coordinate ledger of every 3D volume region used during dataset generation "
            "and model training. Audited against manifests/reserved_regions.json via ink3d-audit."
        ),
        "total_cubes": len(existing_regions),
        "regions": existing_regions,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger_payload, indent=2) + "\n", encoding="utf-8")

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"Post-build compliance audit FAILED with {len(violations)} violation(s): {violations[:3]}")
    print(f"\nSaved {len(new_regions)} new cubes (total={count}). Compliance audit PASSED (0 violations).")
    return new_regions


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-leakage 3D ink training cubes from S3 Open Data")
    ap.add_argument("--catalog", type=Path, default=Path("manifests/training_catalog.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/shards"))
    ap.add_argument("--ledger", type=Path, default=Path("manifests/training_regions_used.json"))
    ap.add_argument(
        "--scrolls",
        nargs="*",
        default=["PHerc0139", "PHerc0814", "PHerc0500P2", "PHerc0841", "PHerc0009B", "PHerc0172"],
        help="Training-eligible non-GP scroll IDs to stream",
    )
    ap.add_argument("--crop-size", type=int, default=128, help="Cubic crop edge in voxels (<=256 at 9.36um)")
    ap.add_argument("--max-segments-per-scroll", type=int, default=6)
    ap.add_argument("--cubes-per-segment", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-surface-fusion", action="store_true")
    args = ap.parse_args(argv)

    build_dataset_from_catalog(
        catalog_path=args.catalog,
        out_dir=args.out_dir,
        ledger_path=args.ledger,
        scroll_ids=args.scrolls,
        crop_size=args.crop_size,
        max_segments_per_scroll=args.max_segments_per_scroll,
        cubes_per_segment=args.cubes_per_segment,
        seed=args.seed,
        use_surface_prediction_fusion=not args.no_surface_fusion,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
