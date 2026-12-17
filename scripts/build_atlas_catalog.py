"""Build strictly compliant Stage 3 `Qualzz20/ATLAS-15k` (`revision=fabd0c5`) non-GP pilot catalog.

Compliance & provenance guarantees:
1. Pinned strictly to `Qualzz20/ATLAS-15k` commit `fabd0c5` (explicitly whitelisted on scrollprize.org/prizes).
2. Excludes ALL 13 Grand Prize reserved scrolls (`load_reserved_rules()`), ALL existing Round 7/8/9
   train/val scrolls, AND any row where `3DINK_PRIZE_ALLOWED != True`.
3. Validates the EXPANDED CT bounding box (`box_min - pad`, `box_max + pad`, covering both 192^3 crops
   and +/-16 voxel 2D reader normal context) through `validate_training_region` (fail-closed!).
4. Attaches exact verified L0 `surface-m7` OME-Zarr URLs from Vesuvius S3 metadata for neighbor-safe
   off-sheet protection on all 8 M7-equipped new ATLAS scans (`0175A/B`, `0483A/B`, `0490A/B`, `0846A/B`).
5. Holds out `PHerc0483A/B` by default as a 100% unseen blind 8.64 um family (`val_atlas_8.64um_blind`)
   unless `--include-0483-in-train` is explicitly set.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ink3d.compliance import (
    TrainingRegion,
    load_reserved_rules,
    validate_crop_physical_size,
    validate_training_region,
)

ATLAS_REPO = "Qualzz20/ATLAS-15k"
ATLAS_REVISION = "fabd0c5"
ATLAS_NUM_SHARDS = 18

EXISTING_TRAIN_VAL_SCROLLS: set[str] = {
    "PHerc0009B",
    "PHerc0139",
    "PHerc0172",
    "PHerc0306B",
    "PHerc0343",
    "PHerc0343P",
    "PHerc0500P2",
    "PHerc0814",
    "PHerc0841",
    "PHerc1667",
    "PHercParis4",
}

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"

# Verified S3 L0 OME-Zarr & surface-m7 URLs for the 9 brand-new non-GP ATLAS scans
ATLAS_NEW_SCROLL_SPECS: dict[str, dict[str, Any]] = {
    "PHerc0175A": {
        "volume_id": "20250521115057",
        "pixel_size_um": 8.640,
        "family": "PHerc0175_family",
        "domain": "atlas_8.64um",
        "default_split": "train",
        "ome_zarr_url": f"{S3_BASE}PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/",
        "surface_m7_url": f"{S3_BASE}PHerc0175A/representations/predictions/surfaces/20250521115057-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    },
    "PHerc0175B": {
        "volume_id": "20250521125822",
        "pixel_size_um": 8.640,
        "family": "PHerc0175_family",
        "domain": "atlas_8.64um",
        "default_split": "train",
        "ome_zarr_url": f"{S3_BASE}PHerc0175B/volumes/20250521125822-8.640um-1.2m-116keV-masked.zarr/",
        "surface_m7_url": f"{S3_BASE}PHerc0175B/representations/predictions/surfaces/20250521125822-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    },
    "PHerc0483A": {
        "volume_id": "20250521140913",
        "pixel_size_um": 8.640,
        "family": "PHerc0483_family",
        "domain": "val_atlas_8.64um_blind",
        "default_split": "val",
        "ome_zarr_url": f"{S3_BASE}PHerc0483A/volumes/20250521140913-8.640um-1.2m-116keV-masked.zarr/",
        "surface_m7_url": f"{S3_BASE}PHerc0483A/representations/predictions/surfaces/20250521140913-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    },
    "PHerc0483B": {
        "volume_id": "20251124083638",
        "pixel_size_um": 8.640,
        "family": "PHerc0483_family",
        "domain": "val_atlas_8.64um_blind",
        "default_split": "val",
        "ome_zarr_url": f"{S3_BASE}PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr/",
        "surface_m7_url": f"{S3_BASE}PHerc0483B/representations/predictions/surfaces/20251124083638-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    },
    "PHerc0490A": {
        "volume_id": "20250521151210",
        "pixel_size_um": 8.640,
        "family": "PHerc0490_family",
        "domain": "atlas_8.64um",
        "default_split": "train",
        "ome_zarr_url": f"{S3_BASE}PHerc0490A/volumes/20250521151210-8.640um-1.2m-116keV-masked.zarr/",
        "surface_m7_url": f"{S3_BASE}PHerc0490A/representations/predictions/surfaces/20250521151210-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    },
    "PHerc0490B": {
        "volume_id": "20250521151215",
        "pixel_size_um": 8.640,
        "family": "PHerc0490_family",
        "domain": "atlas_8.64um",
        "default_split": "train",
        "ome_zarr_url": f"{S3_BASE}PHerc0490B/volumes/20250521151215-8.640um-1.2m-116keV-masked.zarr/",
        "surface_m7_url": f"{S3_BASE}PHerc0490B/representations/predictions/surfaces/20250521151215-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    },
    "PHerc0846A": {
        "volume_id": "20250728152254",
        "pixel_size_um": 9.362,
        "family": "PHerc0846_family",
        "domain": "atlas_9.36um",
        "default_split": "train",
        "ome_zarr_url": f"{S3_BASE}PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr/",
        "surface_m7_url": f"{S3_BASE}PHerc0846A/representations/predictions/surfaces/20250728152254-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    },
    "PHerc0846B": {
        "volume_id": "20250804142305",
        "pixel_size_um": 9.362,
        "family": "PHerc0846_family",
        "domain": "atlas_9.36um",
        "default_split": "train",
        "ome_zarr_url": f"{S3_BASE}PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/",
        "surface_m7_url": f"{S3_BASE}PHerc0846B/representations/predictions/surfaces/20250804142305-surface-20260413222639-surface-m7-L0-th0.2.zarr/",
    },
    "PHerc1451": {
        "volume_id": "20250521151225",
        "pixel_size_um": 8.640,
        "family": "PHerc1451",
        "domain": "val_atlas_8.64um_blind",
        "default_split": "val",
        "ome_zarr_url": f"{S3_BASE}PHerc1451/volumes/20250521151225-8.640um-1.2m-116keV-masked.zarr/",
        "surface_m7_url": None,
    },
}

# Pilot patch budgets by scroll family (GPT Section 5.3: 224 patches total)
DEFAULT_FAMILY_PILOT_BUDGETS: dict[str, int] = {
    "PHerc0175_family": 64,
    "PHerc0483_family": 40,
    "PHerc0490_family": 24,
    "PHerc0846_family": 96,
    "PHerc1451": 6,
}


def filter_and_select_atlas_patches(
    rows: list[dict[str, Any]],
    *,
    family_budgets: dict[str, int] | None = None,
    min_area_cm2: float = 0.08,
    min_side_vx: int = 160,
    crop_size: int = 192,
    context_pad_vox: int = 120,
    include_0483_in_train: bool = False,
    seed: int = 903,
) -> dict[str, Any]:
    """Filter ATLAS metadata rows fail-closed for GP compliance & select spatially diverse pilot patches."""
    reserved_scrolls, _ = load_reserved_rules()
    budgets = dict(family_budgets or DEFAULT_FAMILY_PILOT_BUDGETS)
    rng = np.random.default_rng(seed)

    eligible_by_family: dict[str, list[dict[str, Any]]] = {}
    rejected_counts: dict[str, int] = {
        "gp_scroll": 0,
        "not_allowed_flag": 0,
        "existing_train_val": 0,
        "unmapped_scroll": 0,
        "too_small": 0,
        "compliance_bbox_fail": 0,
    }

    for r in rows:
        scroll = str(r["scroll"])
        if scroll in reserved_scrolls:
            rejected_counts["gp_scroll"] += 1
            continue
        if not bool(r.get("3DINK_PRIZE_ALLOWED", False)):
            rejected_counts["not_allowed_flag"] += 1
            continue
        if scroll in EXISTING_TRAIN_VAL_SCROLLS:
            rejected_counts["existing_train_val"] += 1
            continue
        if scroll not in ATLAS_NEW_SCROLL_SPECS:
            rejected_counts["unmapped_scroll"] += 1
            continue

        spec = ATLAS_NEW_SCROLL_SPECS[scroll]
        area = float(r.get("area_cm2", 0.0))
        size_vx = [int(v) for v in r.get("size_vx", [0, 0])]
        if area < min_area_cm2 or min(size_vx) < min_side_vx:
            rejected_counts["too_small"] += 1
            continue

        bmin = [int(v) for v in r["box_min_xyz"]]
        bmax = [int(v) for v in r["box_max_xyz"]]
        px_um = float(spec["pixel_size_um"])
        validate_crop_physical_size((crop_size, crop_size, crop_size), px_um)

        # Validate EXPANDED CT bounding box (including 192^3 crop radius + +/-16 vox reader normal halo)
        z0 = max(0, bmin[2] - context_pad_vox)
        z1 = bmax[2] + context_pad_vox
        y0 = max(0, bmin[1] - context_pad_vox)
        y1 = bmax[1] + context_pad_vox
        x0 = max(0, bmin[0] - context_pad_vox)
        x1 = bmax[0] + context_pad_vox
        try:
            validate_training_region(
                TrainingRegion(
                    scroll_id=scroll,
                    volume_id=str(spec["volume_id"]),
                    z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
                    pixel_size_um=px_um,
                    source=f"atlas:{ATLAS_REVISION}:{r['id']}",
                )
            )
        except Exception:
            rejected_counts["compliance_bbox_fail"] += 1
            continue

        split = "train" if (include_0483_in_train and spec["family"] == "PHerc0483_family") else str(spec["default_split"])
        domain = "atlas_8.64um" if (include_0483_in_train and spec["family"] == "PHerc0483_family") else str(spec["domain"])

        entry = {
            "patch_id": str(r["id"]),
            "scroll_id": scroll,
            "family": str(spec["family"]),
            "volume_id": str(spec["volume_id"]),
            "domain": domain,
            "split": split,
            "pixel_size_um": px_um,
            "area_cm2": round(area, 4),
            "size_vx": size_vx,
            "centre_xyz": [int(v) for v in r["centre_xyz"]],
            "box_min_xyz": bmin,
            "box_max_xyz": bmax,
            "expanded_ct_bbox_zyx": [[z0, y0, x0], [z1, y1, x1]],
            "scan_url": str(r.get("scan") or spec["ome_zarr_url"]),
            "ome_zarr_url": str(spec["ome_zarr_url"]),
            "surface_m7_url": spec["surface_m7_url"],
            "parquet_file": str(r.get("parquet_file", "")),
            "row_index": int(r.get("row_index", -1)),
            "atlas_revision": ATLAS_REVISION,
        }
        eligible_by_family.setdefault(str(spec["family"]), []).append(entry)

    # Spatially diverse selection per family (stratify across Z quantiles + scroll A/B, never pick only largest/darkest!)
    selected: list[dict[str, Any]] = []
    family_summary: dict[str, dict[str, Any]] = {}
    for fam in sorted(eligible_by_family.keys()):
        pool = eligible_by_family[fam]
        budget = int(budgets.get(fam, 0))
        if budget <= 0:
            continue
        # Sort by (scroll_id, centre_z, patch_id) and draw evenly-spaced strata + small jitter
        pool_sorted = sorted(pool, key=lambda e: (e["scroll_id"], e["centre_xyz"][2], e["patch_id"]))
        if len(pool_sorted) <= budget:
            picked = pool_sorted
        else:
            edges = np.linspace(0, len(pool_sorted), num=budget + 1, dtype=int)
            picked = []
            for i in range(budget):
                lo, hi = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
                j = int(rng.integers(lo, hi))
                picked.append(pool_sorted[j])
        selected.extend(picked)
        family_summary[fam] = {
            "eligible": len(pool),
            "selected": len(picked),
            "total_area_cm2": round(sum(e["area_cm2"] for e in picked), 2),
            "scrolls": sorted({e["scroll_id"] for e in picked}),
            "split": picked[0]["split"] if picked else "unknown",
        }

    return {
        "atlas_repo": ATLAS_REPO,
        "atlas_revision": ATLAS_REVISION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "crop_size": int(crop_size),
        "context_pad_vox": int(context_pad_vox),
        "include_0483_in_train": bool(include_0483_in_train),
        "rejected_counts": rejected_counts,
        "family_summary": family_summary,
        "total_selected_patches": len(selected),
        "patches": selected,
    }


def fetch_atlas_metadata_rows_pyarrow(
    *,
    num_shards: int = ATLAS_NUM_SHARDS,
) -> list[dict[str, Any]]:
    """Stream ONLY metadata columns (skipping x/y/z!) from pinned `Qualzz20/ATLAS-15k@fabd0c5` Parquets."""
    import fsspec
    import pyarrow.parquet as pq

    meta_cols = [
        "id", "scroll", "scan", "voxel_um", "size_vx",
        "centre_xyz", "box_min_xyz", "box_max_xyz", "area_cm2", "3DINK_PRIZE_ALLOWED",
    ]
    rows: list[dict[str, Any]] = []
    fs = fsspec.filesystem("https")
    for i in range(num_shards):
        rel = f"data/train-{i:05d}-of-{num_shards:05d}.parquet"
        url = f"https://huggingface.co/datasets/{ATLAS_REPO}/resolve/{ATLAS_REVISION}/{rel}"
        print(f"Reading metadata columns from {rel} ...", flush=True)
        with fs.open(url, "rb") as f:
            tbl = pq.read_table(f, columns=meta_cols)
        d = tbl.to_pydict()
        n = tbl.num_rows
        for r_idx in range(n):
            row = {k: d[k][r_idx] for k in meta_cols}
            row["parquet_file"] = rel
            row["row_index"] = r_idx
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build strictly compliant ATLAS-15k (fabd0c5) Stage 3 pilot catalog")
    ap.add_argument("--out", type=Path, default=Path("manifests/atlas_round9_catalog.json"))
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--min-area-cm2", type=float, default=0.08)
    ap.add_argument("--min-side-vx", type=int, default=160)
    ap.add_argument("--include-0483-in-train", action="store_true")
    ap.add_argument("--scale-pilot", type=float, default=1.0, help="Multiplier on default 224-patch pilot budgets")
    ap.add_argument("--seed", type=int, default=903)
    args = ap.parse_args(argv)

    budgets = {k: max(1, int(round(v * args.scale_pilot))) for k, v in DEFAULT_FAMILY_PILOT_BUDGETS.items()}
    rows = fetch_atlas_metadata_rows_pyarrow()
    catalog = filter_and_select_atlas_patches(
        rows,
        family_budgets=budgets,
        min_area_cm2=args.min_area_cm2,
        min_side_vx=args.min_side_vx,
        crop_size=args.crop_size,
        include_0483_in_train=args.include_0483_in_train,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(f"Saved ATLAS-15k ({ATLAS_REVISION}) catalog -> {args.out}", flush=True)
    print(json.dumps(catalog["family_summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
