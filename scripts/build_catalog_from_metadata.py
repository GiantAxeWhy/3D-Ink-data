"""Generate verified manifests/reserved_regions.json and manifests/training_catalog.json
from the official Vesuvius Challenge S3 open-data metadata and live OME-Zarr headers.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
METADATA_URL = S3_BASE + "metadata.min.json"

# Exact 13 eligible 2027 Grand Prize 8-9 um scroll volumes listed on https://scrollprize.org/prizes
GRAND_PRIZE_2027_VOLUMES: dict[str, str] = {
    "PHerc0125": "20250821151825",
    "PHerc0191": "20250821151635",
    "PHerc0211": "20250821151803",
    "PHerc0257": "20250821151750",
    "PHerc0268": "20251110183117",
    "PHerc0358": "20250821151737",
    "PHerc0800": "20250521135224",
    "PHerc0813": "20250821151723",
    "PHerc0826": "20250821151701",
    "PHerc1203": "20250820131727",
    "PHerc1218": "20250521120456",
    "PHerc1447": "20250521151220",
    "PHerc1545": "20250821151648",
}

# Zero-overlap scrolls used for training (none are in GRAND_PRIZE_2027_VOLUMES).
TRAINING_SCROLL_IDS: list[str] = [
    "PHerc0139",
    "PHerc0814",
    "PHerc0500P2",
    "PHerc0841",
    "PHerc0009B",
    "PHerc0172",
    "PHercParis4",
    "PHerc1667",
    "PHerc0332",
]

# Strictly vetted pre-GP ink-detection pseudo-label patterns to eliminate any risk
# of indirect teacher contamination from reserved top-third regions.
# - new_canon_autoresearch_recipe (2026-04-17): 2.4 um canonical detector trained on non-GP scrolls
# - mrg20736-1um (2026-07-09): 1.129 um detector on PHerc0139
# - timesformer_scroll5 (2025-12-22): Scroll 5 (PHerc0172) 7.91 um detector
# - ink9um-hybrid3d2d (2026-08-14): trained strictly on PHerc0139, PHerc1667, PHercParis4, PHerc0814
VETTED_INK_PRED_PATTERNS = (
    "new_canon_autoresearch_recipe",
    "mrg20736-1um",
    "timesformer_scroll5",
    "ink9um-hybrid3d2d",
)

# Explicitly whitelisted by 3D Ink Detection Prize rules:
# "The one exception is the DINOVOL checkpoints released by the Vesuvius Challenge team
# on Hugging Face: you may use them in any of these ways even if they were trained on reserved regions."
WHITELISTED_DINOVOL_CHECKPOINTS = [
    {
        "repo_id": "scrollprize/dinovol_ps8_9.6um_101626",
        "filename": "teacher_305k.pt",
        "target_resolution_um": 9.6,
        "patch_size": 8,
        "rule_basis": "Explicitly exempted DINOVOL checkpoint on Hugging Face",
    },
    {
        "repo_id": "scrollprize/dinovol_8um_ps192_102126",
        "filename": "teacher_step_640000.pt",
        "target_resolution_um": 8.0,
        "crop_size": 192,
        "rule_basis": "Explicitly exempted DINOVOL checkpoint on Hugging Face",
    },
    {
        "repo_id": "scrollprize/dinovol_v2_ps8_with_paris4_352500",
        "filename": "checkpoint",
        "target_resolution_um": 2.4,
        "patch_size": 8,
        "rule_basis": "Explicitly exempted DINOVOL checkpoint on Hugging Face",
    },
]


def _resolve_origin_url(origin: dict[str, Any]) -> str:
    roots = origin.get("access_roots", [])
    path = origin.get("path", "").lstrip("/")
    for r in roots:
        url = r.get("url", "")
        if url == "s3://vesuvius-challenge-open-data":
            return S3_BASE + path
        if url.startswith("https://"):
            return url.rstrip("/") + "/" + path
    return S3_BASE + path


def _fetch_json(url: str, timeout: int = 15) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        raw = resp.read()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))


def _fetch_zarr_shape(base_url: str) -> dict[str, Any]:
    base_url = base_url.rstrip("/") + "/"
    for suffix in ("0/.zarray", "0/zarr.json", ".zarray"):
        try:
            obj = _fetch_json(base_url + suffix)
            chunks = obj.get("chunks") or obj.get("chunk_grid", {}).get("configuration", {}).get("chunk_shape")
            return {
                "shape": obj.get("shape"),
                "chunks": chunks,
                "dtype": obj.get("dtype") or obj.get("data_type"),
                "zarr_meta_file": suffix,
            }
        except Exception:
            continue
    return {"shape": None, "chunks": None, "dtype": None, "zarr_meta_file": None}


def build_manifests(
    metadata_path: Path | None,
    shapes_cache_path: Path | None,
    out_dir: Path,
) -> None:
    if metadata_path and metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        meta = _fetch_json(METADATA_URL, timeout=30)

    shapes_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if shapes_cache_path and shapes_cache_path.exists():
        for entry in json.loads(shapes_cache_path.read_text(encoding="utf-8")):
            if entry.get("shape"):
                shapes_by_key[(entry["scroll_id"], entry["volume_id"])] = {
                    "shape": entry["shape"],
                    "chunks": entry.get("chunks"),
                    "dtype": entry.get("dtype"),
                    "zarr_meta_file": entry.get("zarr_meta_file"),
                }

    samples = meta["samples"]
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Reserved regions manifest (13 Grand Prize volumes + any sibling scans on GP scrolls)
    reserved_volumes: list[dict[str, Any]] = []
    missing_shape_urls: list[tuple[dict[str, Any], str]] = []

    for scroll_id, gp_vol_id in sorted(GRAND_PRIZE_2027_VOLUMES.items()):
        vols = samples[scroll_id].get("volumes", {})
        for vol_id, vol in sorted(vols.items()):
            props = vol.get("properties", {})
            ome_url = None
            ome_path = None
            surf_url = None
            for d in vol.get("data", []):
                if d.get("type") == "ome-zarr" and ome_url is None:
                    ome_url = _resolve_origin_url(d["origins"][0])
                    ome_path = d["origins"][0]["path"]
                elif d.get("type") == "surface-prediction-zarr" and surf_url is None:
                    surf_url = _resolve_origin_url(d["origins"][0])

            is_primary_gp = vol_id == gp_vol_id
            shape_info = shapes_by_key.get((scroll_id, vol_id), {})
            shape = shape_info.get("shape")
            z_total = shape[0] if shape else None
            # Highest-z third of the z-voxel range: conservatively floor(2 * Z / 3)
            z_reserved_start = (z_total * 2) // 3 if z_total is not None else None

            record: dict[str, Any] = {
                "scroll_id": scroll_id,
                "volume_id": vol_id,
                "is_primary_gp_eval_volume": is_primary_gp,
                "policy": "reserve_top_third" if is_primary_gp else "reserve_entire_sibling_scan",
                "pixel_size_um": props.get("pixel_size_um"),
                "energy_keV": props.get("energy_keV"),
                "ome_zarr_path": ome_path,
                "ome_zarr_url": ome_url,
                "surface_prediction_url": surf_url,
                "shape_zyx": shape,
                "chunks_zyx": shape_info.get("chunks"),
                "dtype": shape_info.get("dtype"),
                "z_reserved_min": z_reserved_start if is_primary_gp else 0,
                "z_reserved_max_exclusive": z_total,
            }
            if shape is None and ome_url:
                missing_shape_urls.append((record, ome_url))
            reserved_volumes.append(record)

    if missing_shape_urls:
        with ThreadPoolExecutor(max_workers=8) as ex:
            fetched = list(ex.map(lambda pair: _fetch_zarr_shape(pair[1]), missing_shape_urls))
        for (record, _), info in zip(missing_shape_urls, fetched):
            if info["shape"]:
                record["shape_zyx"] = info["shape"]
                record["chunks_zyx"] = info["chunks"]
                record["dtype"] = info["dtype"]
                z_total = info["shape"][0]
                record["z_reserved_max_exclusive"] = z_total
                record["z_reserved_min"] = (z_total * 2) // 3 if record["is_primary_gp_eval_volume"] else 0

    reserved_manifest = {
        "schema_version": "1.0.0",
        "generated_at_utc": generated_at,
        "prize": "Vesuvius Challenge 3D Ink Detection Prize (deadline 2027-01-10 23:59 PT)",
        "rule_summary": (
            "Highest-z third of each 8-9 um scroll volume listed under the 2027 Grand Prize "
            "(13 volumes), plus any other scan at any resolution covering the same physical region. "
            "No supervised training, fine-tuning, self-supervised pretraining, distillation, "
            "pseudo-labeling, or manual labeling is permitted on these regions."
        ),
        "max_crop_physical_mm": 2.5,
        "reserved_scroll_ids": sorted(GRAND_PRIZE_2027_VOLUMES.keys()),
        "volumes": reserved_volumes,
    }

    # 2. Training catalog (strictly non-GP scrolls, paired 7.9-9.4 um volumes + vetted tifxyz/ink pairs)
    training_scrolls: list[dict[str, Any]] = []
    for scroll_id in TRAINING_SCROLL_IDS:
        assert scroll_id not in GRAND_PRIZE_2027_VOLUMES, f"Refusing GP scroll in training catalog: {scroll_id}"
        s = samples[scroll_id]

        # Select native 7.9-9.6 um volumes + PHercParis4 2.4 um volume (which has official 3D ink zarr)
        vol_entries: list[dict[str, Any]] = []
        target_vol_ids: set[str] = set()
        for vol_id, vol in sorted(s.get("volumes", {}).items()):
            um = vol.get("properties", {}).get("pixel_size_um")
            keV = vol.get("properties", {}).get("energy_keV")
            ome_url = None
            ome_path = None
            surf_urls: list[str] = []
            ink3d_urls: list[str] = []
            for d in vol.get("data", []):
                t = d.get("type")
                u = _resolve_origin_url(d["origins"][0])
                if t == "ome-zarr" and ome_url is None:
                    ome_url = u
                    ome_path = d["origins"][0]["path"]
                elif t == "surface-prediction-zarr":
                    # Only include vetted pre-GP surface predictions (April 2026 or earlier); prefer surface-m7 first
                    if any(tag in u for tag in ("20260413", "20260203", "20250701")):
                        surf_urls.append(u)
                        surf_urls.sort(key=lambda x: (0 if "surface-m7" in x else 1, x))
                elif t == "ink-detection-3d-zarr":
                    # Verified April 2026 PHercParis4 3D ink (arXiv:2606.29085, 8 non-GP scrolls)
                    if "20260428" in u:
                        ink3d_urls.append(u)

            if ome_url and um is not None and (7.5 <= um <= 10.0 or len(ink3d_urls) > 0):
                shape_info = shapes_by_key.get((scroll_id, vol_id), {})
                vol_entries.append({
                    "volume_id": vol_id,
                    "pixel_size_um": um,
                    "energy_keV": keV,
                    "ome_zarr_path": ome_path,
                    "ome_zarr_url": ome_url,
                    "shape_zyx": shape_info.get("shape"),
                    "chunks_zyx": shape_info.get("chunks"),
                    "dtype": shape_info.get("dtype"),
                    "surface_prediction_urls": surf_urls,
                    "ink3d_prediction_urls": ink3d_urls,
                    "max_valid_crop_voxels": int(math.floor(2500.0 / um)),
                })
                target_vol_ids.add(vol_id)

        # Pair non-superseded tifxyz mapped onto target volumes with vetted ink-detection TIFFs
        paired_segments: list[dict[str, Any]] = []
        for seg_id, seg in sorted(s.get("segments", {}).items()):
            tifs_for_target: list[dict[str, str]] = []
            vetted_inks: list[dict[str, str]] = []
            for d in seg.get("data", []):
                t = d.get("type")
                props = d.get("properties", {})
                if props.get("superseded_by"):
                    continue
                origin = d["origins"][0]
                path = origin["path"]
                url = _resolve_origin_url(origin)
                if t == "tifxyz-transformed":
                    matched_vid = next((vid for vid in target_vol_ids if vid in path), None)
                    if matched_vid:
                        tifs_for_target.append({
                            "target_volume_id": matched_vid,
                            "tifxyz_path": path,
                            "tifxyz_url": url,
                        })
                elif t == "ink-detection":
                    matched_pat = next((p for p in VETTED_INK_PRED_PATTERNS if p in path), None)
                    if matched_pat:
                        vetted_inks.append({
                            "recipe": matched_pat,
                            "ink_path": path,
                            "ink_url": url,
                        })
            if tifs_for_target and vetted_inks:
                # Prefer highest-resolution / canonical recipe first
                vetted_inks.sort(key=lambda x: VETTED_INK_PRED_PATTERNS.index(x["recipe"]))
                paired_segments.append({
                    "segment_id": seg_id,
                    "long_id": seg.get("long_id"),
                    "tifxyz_mappings": tifs_for_target,
                    "vetted_ink_maps": vetted_inks,
                })

        training_scrolls.append({
            "scroll_id": scroll_id,
            "volumes": vol_entries,
            "paired_segment_count": len(paired_segments),
            "paired_segments": paired_segments,
        })

    training_catalog = {
        "schema_version": "1.0.0",
        "generated_at_utc": generated_at,
        "zero_leakage_policy": (
            "Strictly excludes all 13 2027 Grand Prize scrolls from training. "
            "Only uses pre-GP vetted 2D/3D ink supervision (new_canon_autoresearch_recipe, "
            "mrg20736-1um, timesformer_scroll5, ink9um-hybrid3d2d, April-2026 PHercParis4 ink3d, "
            "and Hugging Face scrollprize/datasets ink_9um human-curated labels) plus "
            "rule-exempted DINOVOL checkpoints."
        ),
        "huggingface_curated_labels": {
            "ink_9um": "https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um",
            "ink_labels": "https://huggingface.co/buckets/scrollprize/datasets/tree/ink",
            "surface_labels": "https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces",
            "scrolls_covered": ["PHerc0139", "PHerc1667", "PHercParis4", "PHerc0814", "PHerc0009B", "PHerc0500P2", "PHerc0841"],
        },
        "whitelisted_dinovol_checkpoints": WHITELISTED_DINOVOL_CHECKPOINTS,
        "scrolls": training_scrolls,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reserved_regions.json").write_text(
        json.dumps(reserved_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "training_catalog.json").write_text(
        json.dumps(training_catalog, indent=2) + "\n", encoding="utf-8"
    )

    total_pairs = sum(sc["paired_segment_count"] for sc in training_scrolls)
    print(f"Wrote {out_dir / 'reserved_regions.json'} ({len(reserved_volumes)} volumes)")
    print(f"Wrote {out_dir / 'training_catalog.json'} ({len(training_scrolls)} scrolls, {total_pairs} paired segments)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build verified Vesuvius 3D Ink Detection manifests")
    ap.add_argument("--metadata", type=Path, default=None, help="Optional local metadata.min.json")
    ap.add_argument("--shapes-cache", type=Path, default=None, help="Optional local zarr_shapes.json")
    ap.add_argument("--out-dir", type=Path, default=Path("manifests"))
    args = ap.parse_args()
    build_manifests(args.metadata, args.shapes_cache, args.out_dir)


if __name__ == "__main__":
    main()
