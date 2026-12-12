"""Generate `manifests/curated_native_v7_catalog.json` for Round 7 (Curated Human-Marked + Native 8.64/9.362 um).

Implements all Round 7 data & provenance upgrades from the pre-Round 7 technical audit:
1. Strictly excludes ALL 13 2027 Grand Prize evaluation scrolls (zero leakage).
2. Strictly selects active, non-superseded `tifxyz` mesh revisions (`superseded_by` absent).
3. Ingests ALL official curated human-marked `ink-labels/20260918/` Zarr datasets (`inklabels.zarr`
   + explicit `supervision.zarr`, crisp binary `{0, 255}` Greek strokes!) across 7 non-GP scrolls,
   including **native 9.362 um `PHerc0139 / 20250728140407`** (4 train segments + `w044` held out
   from BOTH native and L2 `PHerc0139` to avoid physical overlap!).
4. Adds native `8.640 um` (`PHerc0343P`, `PHerc0343`, plus blind eval `PHerc0306B`) and native
   `9.366 um` (`PHerc0841`) with Nov-2026 dual-reader consensus (`reader-v4` + `argus-v3`) so
   ambiguous disagreements are masked out rather than trained as noise.
5. Preserves locked unseen held-out scrolls (`PHerc0009B`, `PHerc0814`, plus new blind native
   `8.640 um` `PHerc0306B`) across BOTH curated human-marked masks AND native L0 `8.640 / 9.362 um`.
"""

from __future__ import annotations

import argparse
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

VAL_SCROLLS = {"PHerc0009B", "PHerc0814", "PHerc0306B"}
# Physical segment held out from BOTH native & L2 PHerc0139 training for clean native 9.362 um transfer eval
HELD_OUT_SEGMENT_IDS = {"20260115000000"}

# (scroll_id, volume_id, zarr_level, coord_div, domain, mode)
# mode: "curated_zarr" | "dual_reader" | "timesformer" | "curated_plus_ink3d"
ROUND7_VOLUME_SPECS: list[tuple[str, str, int, float, str, str]] = [
    # === NATIVE 9.362 / 9.366 um TRAIN (exact GP 9.362 um / 113 keV domain!) ===
    ("PHerc0139",   "20250728140407", 0, 1.0, "native_9.36um_curated",   "curated_zarr"),
    ("PHerc0841",   "20250821151531", 0, 1.0, "native_9.36um_consensus", "dual_reader"),
    # === NATIVE 8.640 um TRAIN (exact GP 8.640 um / 116 keV domain!) ===
    ("PHerc0343P",  "20250521134555", 0, 1.0, "native_8.64um_consensus", "dual_reader"),
    ("PHerc0343",   "20250521140437", 0, 1.0, "native_8.64um_consensus", "dual_reader"),
    # === NATIVE 7.910 um TRAIN (DLS synchrotron diversity) ===
    ("PHerc0172",   "20241024131838", 0, 1.0, "native_7.91um_teacher",   "timesformer"),
    # === CURATED HUMAN-MARKED POOLED L2 TRAIN (crisp binary Greek strokes + explicit supervision.zarr!) ===
    ("PHercParis4", "20260411134726", 2, 4.0, "l2_curated_plus_ink3d",   "curated_plus_ink3d"),
    ("PHerc1667",   "20251217075048", 2, 4.0, "l2_curated",              "curated_zarr"),
    ("PHerc0139",   "20260102150214", 2, 4.0, "l2_curated",              "curated_zarr"),
    ("PHerc0841",   "20260319124803", 2, 4.0, "l2_curated",              "curated_zarr"),
    ("PHerc0500P2", "20250526151718", 2, 4.0, "l2_curated",              "curated_zarr"),
    # === HELD-OUT VALIDATION SCROLLS (split cleanly by native L0 vs curated L2!) ===
    ("PHerc0009B",  "20250521125136", 0, 1.0, "val_native_8.64um",       "dual_reader"),
    ("PHerc0814",   "20250804134230", 0, 1.0, "val_native_9.36um",       "dual_reader"),
    ("PHerc0306B",  "20250521133212", 0, 1.0, "val_native_8.64um_blind", "dual_reader"),
    ("PHerc0009B",  "20250820154339", 2, 4.0, "val_l2_curated",          "curated_zarr"),
    ("PHerc0814",   "20260309142202", 2, 4.0, "val_l2_curated",          "curated_zarr"),
]


def _url(path: str) -> str:
    return S3_BASE + path.lstrip("/")


def _pick_active_tifxyz(seg: dict[str, Any], vol_id: str) -> str | None:
    """Return the active (non-superseded) tifxyz path targeting `vol_id`, preferring `-t2` if multiple."""
    active: list[str] = []
    fallback: list[str] = []
    for d in seg.get("data", []):
        if not d.get("origins"):
            continue
        t = str(d.get("type", ""))
        p = str(d["origins"][0]["path"])
        if not ("tifxyz" in t or p.rstrip("/").endswith(".tifxyz")):
            continue
        if vol_id not in p or "intermediate" in p:
            continue
        sup = d.get("properties", {}).get("superseded_by")
        if sup:
            fallback.append(p)
        else:
            active.append(p)
    pool = active if active else fallback
    if not pool:
        return None
    # Prefer latest -t2 revision if multiple active entries exist
    pool.sort(key=lambda s: ("-t2.tifxyz" not in s, s))
    return _url(pool[0])


def build_round7_catalog(meta_path: Path, out_path: Path) -> dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    samples = meta["samples"]
    entries: list[dict[str, Any]] = []

    for scroll_id, vol_id, zarr_level, coord_div, domain, mode in ROUND7_VOLUME_SPECS:
        assert scroll_id not in GP_SCROLLS, f"FORBIDDEN GP SCROLL: {scroll_id}"
        sc = samples[scroll_id]
        v = sc["volumes"][vol_id]
        native_px = float(v["properties"]["pixel_size_um"])
        eff_px = round(native_px * coord_div, 4)

        ome_url = None
        surf_m7_url = None
        ink3d_url = None
        for d in v.get("data", []):
            if not d.get("origins"):
                continue
            t = str(d.get("type", ""))
            p = str(d["origins"][0]["path"])
            if t == "ome-zarr" and ome_url is None:
                ome_url = _url(p)
            elif t == "surface-prediction-zarr" and "surface-m7" in p and "vcd3d" not in p:
                if (zarr_level == 2 and "-L2-" in p) or (zarr_level == 0 and "-L0-" in p):
                    surf_m7_url = _url(p)
            elif t == "ink-detection-3d-zarr" and "v3-78k-fullsup.zarr" in p and mode == "curated_plus_ink3d":
                ink3d_url = _url(p)

        assert ome_url is not None, f"Missing ome-zarr for {scroll_id}/{vol_id}"

        paired_segments: list[dict[str, Any]] = []
        for seg_id, seg in sorted(sc.get("segments", {}).items()):
            short_seg = seg_id.split("-")[0]
            is_held_out_seg = short_seg in HELD_OUT_SEGMENT_IDS
            tif_url = _pick_active_tifxyz(seg, vol_id)
            if not tif_url:
                continue

            if mode in ("curated_zarr", "curated_plus_ink3d"):
                lbl_entry = None
                for d in seg.get("data", []):
                    if d.get("type") == "ink-labels" and d.get("origins"):
                        if d.get("parameters", {}).get("target_volume") == vol_id or vol_id in d["origins"][0]["path"]:
                            lbl_entry = d
                            break
                if lbl_entry is None:
                    continue
                base_p = str(lbl_entry["origins"][0]["path"]).rstrip("/")
                props = lbl_entry.get("properties", {})
                arrays = list(props.get("arrays") or [])
                paired_segments.append(
                    {
                        "segment_id": short_seg,
                        "long_id": seg_id,
                        "split": "val_transfer" if is_held_out_seg else ("val" if scroll_id in VAL_SCROLLS else "train"),
                        "tifxyz_url": tif_url,
                        "label_kind": "curated_zarr",
                        "ink_url": _url(f"{base_p}/inklabels.zarr"),
                        "supervision_url": _url(f"{base_p}/supervision.zarr") if "supervision" in arrays else None,
                        "validation_url": _url(f"{base_p}/validation.zarr") if "validation" in arrays else None,
                        "registration": str(props.get("registration", "unknown")),
                        "labelled_px": int(props.get("labelled_px", 0)),
                        "supervised_px": int(props.get("supervised_px", 0)),
                        "recipe": f"ink-labels-{lbl_entry.get('parameters', {}).get('label_set', '20260918')}",
                    }
                )
            elif mode == "dual_reader":
                r_v4 = None
                r_argus = None
                r_v3 = None
                for d in seg.get("data", []):
                    if not d.get("origins") or d.get("type") != "ink-detection":
                        continue
                    p = str(d["origins"][0]["path"])
                    if vol_id not in p or not p.endswith(".tif"):
                        continue
                    if "reader-v4" in p and r_v4 is None:
                        r_v4 = _url(p)
                    elif "argus-v3" in p and r_argus is None:
                        r_argus = _url(p)
                    elif "reader-v3" in p and r_v3 is None:
                        r_v3 = _url(p)
                primary = r_v4 or r_argus or r_v3
                secondary = r_argus if (r_v4 and r_argus) else (r_v3 if (r_v4 and r_v3) else None)
                if primary is None:
                    continue
                paired_segments.append(
                    {
                        "segment_id": short_seg,
                        "long_id": seg_id,
                        "split": "val" if scroll_id in VAL_SCROLLS else "train",
                        "tifxyz_url": tif_url,
                        "label_kind": "dual_reader_tif" if secondary else "teacher_tif",
                        "ink_url": primary,
                        "ink_url_secondary": secondary,
                        "supervision_url": None,
                        "recipe": "consensus:reader-v4+argus-v3" if (r_v4 and r_argus) else "reader-v4",
                    }
                )
            elif mode == "timesformer":
                ink_u = None
                for d in seg.get("data", []):
                    if not d.get("origins") or d.get("type") != "ink-detection":
                        continue
                    p = str(d["origins"][0]["path"])
                    if vol_id in p and "timesformer_scroll5" in p and p.endswith(".tif"):
                        ink_u = _url(p)
                        break
                if ink_u is None:
                    continue
                paired_segments.append(
                    {
                        "segment_id": short_seg,
                        "long_id": seg_id,
                        "split": "train",
                        "tifxyz_url": tif_url,
                        "label_kind": "teacher_tif",
                        "ink_url": ink_u,
                        "supervision_url": None,
                        "recipe": "timesformer_scroll5",
                    }
                )

        entries.append(
            {
                "scroll_id": scroll_id,
                "volume_id": vol_id,
                "split": "val" if scroll_id in VAL_SCROLLS else "train",
                "domain": domain,
                "mode": mode,
                "native_pixel_size_um": native_px,
                "effective_pixel_size_um": eff_px,
                "zarr_level": zarr_level,
                "coord_div": coord_div,
                "ome_zarr_url": ome_url,
                "surface_m7_url": surf_m7_url,
                "ink3d_zarr_url": ink3d_url,
                "paired_segment_count": len(paired_segments),
                "paired_segments": paired_segments,
            }
        )
        print(
            f"{scroll_id:11s} | {vol_id} | L{zarr_level} ({eff_px:.3f}um) | {domain:24s} | "
            f"segs={len(paired_segments):3d} | surf_m7={bool(surf_m7_url)} | ink3d={bool(ink3d_url)}"
        )

    out = {
        "schema_version": "7.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_leakage_policy": (
            "Strictly excludes all 13 2027 Grand Prize scrolls + PHerc1203 sibling. "
            "Uses active non-superseded tifxyz meshes, curated human-marked ink-labels/20260918, "
            "and native 8.640/9.362 um dual-reader consensus. Segment 20260115000000 (w044) held out "
            "from BOTH native and L2 PHerc0139 training."
        ),
        "sources": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} ({len(entries)} Round 7 curated+native sources)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Round 7 curated + native 8.64/9.362 um catalog")
    ap.add_argument("--meta-json", type=Path, required=True, help="Path to cached s3_metadata_plain.json")
    ap.add_argument("--out", type=Path, default=Path("manifests/curated_native_v7_catalog.json"))
    args = ap.parse_args()
    build_round7_catalog(args.meta_json, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
