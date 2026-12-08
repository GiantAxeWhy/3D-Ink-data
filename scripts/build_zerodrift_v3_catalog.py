"""Generate `manifests/zerodrift_v3_catalog.json` containing strictly same-volume,
zero-drift (0.000-voxel cross-scan registration error) non-GP training & validation pairs:

- 2.4 um OME-Zarr volumes read at Pyramid Level 2 (8.86-9.61 um isotropic, tifxyz coords / 4.0),
  matching the exact resolution & volume_scale=2 distribution of DINOVOL 8-9.6 um models.
- Native 7.91 / 8.64 / 9.362 um same-volume pairs (level 0, coords / 1.0) matching GP scan physics.
- PHercParis4 April-2026 direct 3D volumetric ink zarr (20260411134726-ink3d-20260428123845-v3-78k-fullsup, L2).

Strictly excludes ALL 13 2027 Grand Prize scroll volumes (zero leakage).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"

GP_SCROLLS = {
    "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268",
    "PHerc0358", "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203",
    "PHerc1218", "PHerc1447", "PHerc1545",
}

# Target zero-drift volume configurations: (scroll_id, volume_id, zarr_level, coord_div, recipe_pattern)
VOLUME_SPECS: list[tuple[str, str, int, float, str]] = [
    ("PHercParis4", "20260411134726", 2, 4.0, "new_canon_autoresearch_recipe"),
    ("PHerc1667",   "20251217075048", 2, 4.0, "new_canon_autoresearch_recipe"),
    ("PHerc0139",   "20260102150214", 2, 4.0, "new_canon_autoresearch_recipe"),
    ("PHerc0500P2", "20250526151718", 2, 4.0, "new_canon_autoresearch_recipe"),
    ("PHerc0172",   "20241024131838", 0, 1.0, "timesformer_scroll5"),
    ("PHerc0841",   "20260319124803", 2, 4.0, "new_canon_autoresearch_recipe"),
    ("PHerc0841",   "20250821151531", 0, 1.0, "ink9um-hybrid3d2d"),
    # Held-out validation scrolls (both zero-drift L2 9.6um AND native 8.64/9.362um!)
    ("PHerc0009B",  "20250820154339", 2, 4.0, "new_canon_autoresearch_recipe"),
    ("PHerc0009B",  "20250521125136", 0, 1.0, "ink9um-hybrid3d2d"),
    ("PHerc0814",   "20260309142202", 2, 4.0, "new_canon_autoresearch_recipe"),
    ("PHerc0814",   "20250804134230", 0, 1.0, "ink9um-hybrid3d2d"),
]


def _url(origin: dict[str, Any]) -> str:
    return S3_BASE + origin["path"].lstrip("/")


def build_zerodrift_catalog(meta_path: Path, out_path: Path) -> dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    samples = meta["samples"]
    entries: list[dict[str, Any]] = []

    for scroll_id, vol_id, zarr_level, coord_div, recipe_pat in VOLUME_SPECS:
        assert scroll_id not in GP_SCROLLS, f"FORBIDDEN GP SCROLL: {scroll_id}"
        sc = samples[scroll_id]
        v = sc["volumes"][vol_id]
        native_px = float(v["properties"]["pixel_size_um"])
        eff_px = round(native_px * coord_div, 4)

        ome_url = None
        surf_l2_url = None
        ink3d_url = None
        for d in v.get("data", []):
            if not d.get("origins"):
                continue
            t = str(d.get("type", ""))
            p = d["origins"][0]["path"]
            if t == "ome-zarr" and ome_url is None:
                ome_url = _url(d["origins"][0])
            elif t == "surface-prediction-zarr" and "surface-m7" in p and "vcd3d" not in p:
                if (zarr_level == 2 and "-L2-" in p) or (zarr_level == 0 and "-L0-" in p):
                    surf_l2_url = _url(d["origins"][0])
            elif t == "ink-detection-3d-zarr" and "v3-78k-fullsup.zarr" in p:
                ink3d_url = _url(d["origins"][0])

        assert ome_url is not None, f"Missing ome-zarr for {scroll_id}/{vol_id}"

        paired_segments: list[dict[str, Any]] = []
        for seg_id, seg in sorted(sc.get("segments", {}).items()):
            tif_url = None
            ink_url = None
            for d in seg.get("data", []):
                if not d.get("origins"):
                    continue
                t = str(d.get("type", ""))
                p = d["origins"][0]["path"]
                if ("tifxyz" in t or p.rstrip("/").endswith(".tifxyz")) and vol_id in p and "intermediate" not in p:
                    if tif_url is None:
                        tif_url = _url(d["origins"][0])
                elif ("ink" in t or "ink-detection" in p) and vol_id in p and recipe_pat in p and p.endswith(".tif"):
                    if ink_url is None:
                        ink_url = _url(d["origins"][0])
            if tif_url and ink_url:
                paired_segments.append(
                    {
                        "segment_id": seg_id.split("-")[0],
                        "long_id": seg_id,
                        "tifxyz_url": tif_url,
                        "ink_url": ink_url,
                        "recipe": recipe_pat,
                    }
                )

        entries.append(
            {
                "scroll_id": scroll_id,
                "volume_id": vol_id,
                "native_pixel_size_um": native_px,
                "effective_pixel_size_um": eff_px,
                "zarr_level": zarr_level,
                "coord_div": coord_div,
                "ome_zarr_url": ome_url,
                "surface_m7_url": surf_l2_url,
                "ink3d_zarr_url": ink3d_url,
                "recipe": recipe_pat,
                "paired_segment_count": len(paired_segments),
                "paired_segments": paired_segments,
            }
        )
        print(
            f"{scroll_id:12s} | vol={vol_id} | L{zarr_level} ({eff_px:.3f}um) | "
            f"segs={len(paired_segments):3d} | surf={bool(surf_l2_url)} | ink3d={bool(ink3d_url)} | {recipe_pat}"
        )

    out = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_leakage_policy": "Strictly excludes all 13 2027 Grand Prize scrolls. Strictly same-volume (0-voxel registration drift) pairs only.",
        "sources": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} ({len(entries)} zero-drift volume sources)")
    return out


if __name__ == "__main__":
    build_zerodrift_catalog(
        Path("/Users/wanghaoyi/.gemini/antigravity/brain/822aa5db-e993-4982-a121-4d5e5e0167cc/scratch/s3_metadata_plain.json"),
        Path("/Users/wanghaoyi/Desktop/公司相关/fde/3D-Ink-data/manifests/zerodrift_v3_catalog.json"),
    )
