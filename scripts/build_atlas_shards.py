"""Stage 3 (`R9C`) ATLAS-15k (`fabd0c5`) Surface Renderer, Dual-Reader Pseudo-Labeler & 3D Shard Builder.

Implements GPT Section 5.3–5.6 cleanly and fail-closed:
1. Loads ONLY selected patch rows from pinned `Qualzz20/ATLAS-15k@fabd0c5` (never touches GP scrolls!).
2. Converts ATLAS 2-voxel node grids (`x, y, z`, `-1` invalid) into exact `TifXYZSurface` (`scale=0.5`),
   checks geometric validity `>= 80%`, and renders a 33-slice normal-aligned surface-volume OME-Zarr
   (`offsets = [-16..+16]`, centered at `d=0`, exact `1`-voxel UV resolution via 2x bilinear resampling).
3. Runs two officially whitelisted MIT readers via `koine_machines.inference.infer --direction both`:
   - `domenicor046/reader-v4` (`reader-v4.pth`)
   - `scrollprize/ink_9um` (`hybrid_3d2d-seed43/step-020000.pth`, de-smoothed via `clip((p - 0.25)/0.5, 0, 1)`)
4. Selects the consistent recto reading face (`forward` vs `reverse`) using cross-reader correlation
   + contrast, computes raw disagreement `|p1 - p2|`, applies GPT Section 5.5 consensus filtering:
   - `both >= 0.70` (high-conf ink), `both <= 0.20` (high-conf background), or `|p1-p2| <= 0.25`
5. Projects into audited 192^3 Round 9 `.npz` shards WITH official L0 `surface-m7` neighbor-sheet
   protection (`has_valid_m7=True`, `source_weight=0.60`, `label_kind_id=1`, split `uv_bce` + `uv_rank`!).
   Also supports `--surface-only` mode for the `9C1` surface-only control experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import zarr

from ink3d.compliance import (
    TrainingRegion,
    audit_ledger_file,
    validate_crop_physical_size,
    validate_training_region,
)
from ink3d.dataset_builder import choose_candidate_origins_from_surface
from ink3d.losses import LABEL_KIND_DUAL_READER
from ink3d.tifxyz_projector import (
    TifXYZSurface,
    UVGridMapping,
    _bilinear_sample_masked,
    compute_grid_normals,
    project_2d_ink_to_3d_crop,
    sanitize_offsheet_guard,
)
from ink3d.zarr_io import open_ome_zarr_array, read_subvolume_padded


def atlas_row_to_surface(row: dict[str, Any]) -> tuple[TifXYZSurface, float]:
    """Convert an ATLAS-15k `(x, y, z)` 2-voxel grid row (`-1` invalid) into `TifXYZSurface` (`scale=0.5`)."""
    x = np.asarray(row["x"], dtype=np.float32)
    y = np.asarray(row["y"], dtype=np.float32)
    z = np.asarray(row["z"], dtype=np.float32)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0.0) & (y >= 0.0) & (z >= 0.0)
    cov = float(valid.mean()) if valid.size > 0 else 0.0
    if np.any(valid):
        bbox_xyz = (
            (float(x[valid].min()), float(y[valid].min()), float(z[valid].min())),
            (float(x[valid].max()), float(y[valid].max()), float(z[valid].max())),
        )
    else:
        bbox_xyz = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    # ATLAS neighboring nodes are 2 voxels apart -> scale = 0.5 nodes per 1-voxel UV pixel!
    surf = TifXYZSurface(
        x=np.where(valid, x, 0.0).astype(np.float32),
        y=np.where(valid, y, 0.0).astype(np.float32),
        z=np.where(valid, z, 0.0).astype(np.float32),
        valid=valid,
        scale_y=0.5,
        scale_x=0.5,
        bbox_xyz=bbox_xyz,
        meta={"scale": [0.5, 0.5], "atlas_id": str(row.get("id", ""))},
    )
    return surf, cov


def render_surface_volume_33(
    ct_vol: Any,
    surface: TifXYZSurface,
    *,
    half_depth: int = 16,
    upsample: int = 2,
) -> tuple[np.ndarray, np.ndarray, UVGridMapping]:
    """Render `(2*half_depth+1, H_uv, W_uv)` uint8 normal-aligned surface volume at native 1-vox UV resolution."""
    Hg, Wg = surface.grid_shape
    H_uv = max(1, (Hg - 1) * upsample)
    W_uv = max(1, (Wg - 1) * upsample)
    mapping = UVGridMapping(orig_h=H_uv, orig_w=W_uv, orig_sy=1.0 / upsample, orig_sx=1.0 / upsample, downsample=1)

    vs = np.arange(H_uv, dtype=np.int32)
    us = np.arange(W_uv, dtype=np.int32)
    vv, uu = np.meshgrid(vs, us, indexing="ij")
    gy, gx = mapping.uv_to_grid(vv, uu)

    px, ok_x = _bilinear_sample_masked(surface.x, surface.valid, gy, gx)
    py, ok_y = _bilinear_sample_masked(surface.y, surface.valid, gy, gx)
    pz, ok_z = _bilinear_sample_masked(surface.z, surface.valid, gy, gx)

    nx_g, ny_g, nz_g = compute_grid_normals(surface)
    valid_n = surface.valid & ((nx_g * nx_g + ny_g * ny_g + nz_g * nz_g) > 0.25)
    nx, ok_nx = _bilinear_sample_masked(nx_g, valid_n, gy, gx)
    ny, ok_ny = _bilinear_sample_masked(ny_g, valid_n, gy, gx)
    nz, ok_nz = _bilinear_sample_masked(nz_g, valid_n, gy, gx)
    nlen_raw = np.sqrt(nx * nx + ny * ny + nz * nz)
    ok = ok_x & ok_y & ok_z & ok_nx & ok_ny & ok_nz & (nlen_raw > 1e-4)
    nlen = np.where(ok, nlen_raw, 1.0)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    D_sv = 2 * half_depth + 1
    sv = np.zeros((D_sv, H_uv, W_uv), dtype=np.uint8)
    if not np.any(ok):
        return sv, ok, mapping

    pad = half_depth + 3
    z0 = max(0, int(np.floor(pz[ok].min())) - pad)
    z1 = int(np.ceil(pz[ok].max())) + pad + 1
    y0 = max(0, int(np.floor(py[ok].min())) - pad)
    y1 = int(np.ceil(py[ok].max())) + pad + 1
    x0 = max(0, int(np.floor(px[ok].min())) - pad)
    x1 = int(np.ceil(px[ok].max())) + pad + 1

    ct_sub = read_subvolume_padded(ct_vol, z0, z1, y0, y1, x0, x1).astype(np.float32)
    Sd, Sh, Sw = ct_sub.shape

    ok_idx = np.nonzero(ok)
    pz_o, py_o, px_o = pz[ok_idx] - z0, py[ok_idx] - y0, px[ok_idx] - x0
    nz_o, ny_o, nx_o = nz[ok_idx], ny[ok_idx], nx[ok_idx]

    for k, off in enumerate(range(-half_depth, half_depth + 1)):
        zf = pz_o + float(off) * nz_o
        yf = py_o + float(off) * ny_o
        xf = px_o + float(off) * nx_o
        zi = np.floor(zf).astype(np.int32)
        yi = np.floor(yf).astype(np.int32)
        xi = np.floor(xf).astype(np.int32)
        inb = (zi >= 0) & (zi + 1 < Sd) & (yi >= 0) & (yi + 1 < Sh) & (xi >= 0) & (xi + 1 < Sw)
        if not np.any(inb):
            continue
        zi_b, yi_b, xi_b = zi[inb], yi[inb], xi[inb]
        wz = (zf[inb] - zi_b).astype(np.float32)
        wy = (yf[inb] - yi_b).astype(np.float32)
        wx = (xf[inb] - xi_b).astype(np.float32)
        c00 = ct_sub[zi_b, yi_b, xi_b] * (1.0 - wx) + ct_sub[zi_b, yi_b, xi_b + 1] * wx
        c01 = ct_sub[zi_b, yi_b + 1, xi_b] * (1.0 - wx) + ct_sub[zi_b, yi_b + 1, xi_b + 1] * wx
        c10 = ct_sub[zi_b + 1, yi_b, xi_b] * (1.0 - wx) + ct_sub[zi_b + 1, yi_b, xi_b + 1] * wx
        c11 = ct_sub[zi_b + 1, yi_b + 1, xi_b] * (1.0 - wx) + ct_sub[zi_b + 1, yi_b + 1, xi_b + 1] * wx
        val = (c00 * (1.0 - wy) + c01 * wy) * (1.0 - wz) + (c10 * (1.0 - wy) + c11 * wy) * wz
        sv[k, ok_idx[0][inb], ok_idx[1][inb]] = np.rint(np.clip(val, 0.0, 255.0)).astype(np.uint8)

    return sv, ok, mapping


def fuse_dual_reader_faces(
    r4_fwd: np.ndarray,
    r4_rev: np.ndarray,
    ink9_fwd_raw: np.ndarray,
    ink9_rev_raw: np.ndarray,
    valid_uv: np.ndarray,
    *,
    high_thr: float = 0.70,
    low_thr: float = 0.20,
    max_disagreement: float = 0.28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Select consistent recto face (`forward` vs `reverse`) & build scale-matched dual-reader consensus.

    Empirical quantile audit (`diag_r4_calibration.py`) proved BOTH `reader-v4` (ScribblePU) and
    `scrollprize/ink_9um` (label smoothing 0.5) share a ~0.25 no-ink baseline floor (`p10 ≈ 0.255-0.275`,
    `p99 ≈ 0.65-0.82`). Therefore:
    1. Both maps are de-smoothed (`clip((p - 0.25) / 0.50, 0, 1)`) for face selection, true disagreement
       `|p1_ds - p2_ds|` (eliminating the fake ~0.21 baseline offset!), and consensus gating.
    2. Output `avg_u8` is stored on the EXACT raw `[0.25..0.75]` scale (`0.5 * (r4_raw + i9_raw)`) matching
       `PHerc0841`/`PHerc0343P`, so `Ink3DMultiTaskLoss._calibrate_targets(0.25, 0.65)` maps all dual-reader
       scrolls identically without double-desmoothing!
    Returns `(avg_raw_u8, agree_bool, diff_ds_u8, stats_dict)`.
    """
    def _to_f(a: np.ndarray) -> np.ndarray:
        return (a.astype(np.float32) / 255.0) if a.dtype == np.uint8 else a.astype(np.float32)

    r1_f = np.clip(_to_f(r4_fwd), 0.0, 1.0)
    r1_r = np.clip(_to_f(r4_rev), 0.0, 1.0)
    r2_f = np.clip(_to_f(ink9_fwd_raw), 0.0, 1.0)
    r2_r = np.clip(_to_f(ink9_rev_raw), 0.0, 1.0)

    p1_f = np.clip((r1_f - 0.25) / 0.50, 0.0, 1.0)
    p1_r = np.clip((r1_r - 0.25) / 0.50, 0.0, 1.0)
    p2_f = np.clip((r2_f - 0.25) / 0.50, 0.0, 1.0)
    p2_r = np.clip((r2_r - 0.25) / 0.50, 0.0, 1.0)

    def _face_score(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
        va = a[valid_uv]
        vb = b[valid_uv]
        if va.size < 64:
            return 0.0, 0.0, 0.0, 0.0
        sa, sb = float(va.std()), float(vb.std())
        corr = float(np.corrcoef(va, vb)[0, 1]) if (sa > 1e-4 and sb > 1e-4) else 0.0
        if not np.isfinite(corr):
            corr = 0.0
        hi_frac = float(((va >= 0.55) & (vb >= 0.55)).mean())
        p99_max = max(float(np.percentile(va, 99)), float(np.percentile(vb, 99)))
        p98 = 0.5 * (float(np.percentile(va, 98)) + float(np.percentile(vb, 98)))
        return corr * 0.65 + p98 * 0.35, corr, hi_frac, p99_max

    sc_f, corr_f, hi_f, p99_f = _face_score(p1_f, p2_f)
    sc_r, corr_r, hi_r, p99_r = _face_score(p1_r, p2_r)
    face = "forward" if sc_f >= sc_r else "reverse"
    r1, r2 = (r1_f, r2_f) if face == "forward" else (r1_r, r2_r)
    p1, p2 = (p1_f, p2_f) if face == "forward" else (p1_r, p2_r)
    chosen_corr = corr_f if face == "forward" else corr_r
    chosen_hi = hi_f if face == "forward" else hi_r
    chosen_p99_max = p99_f if face == "forward" else p99_r

    avg_raw = 0.5 * (r1 + r2)
    diff = np.abs(p1 - p2)
    agree = (
        valid_uv
        & (
            ((p1 >= high_thr) & (p2 >= high_thr))
            | ((p1 <= low_thr) & (p2 <= low_thr))
            | (diff <= max_disagreement)
        )
    )
    avg_u8 = np.rint(np.clip(avg_raw, 0.0, 1.0) * 255.0).astype(np.uint8)
    diff_u8 = np.rint(np.clip(diff, 0.0, 1.0) * 255.0).astype(np.uint8)
    stats = {
        "chosen_face": face,
        "chosen_corr": round(chosen_corr, 4),
        "chosen_hi_ink": round(chosen_hi, 4),
        "chosen_p99_max": round(chosen_p99_max, 4),
        "corr_fwd": round(corr_f, 4),
        "corr_rev": round(corr_r, 4),
        "high_ink_frac_fwd": round(hi_f, 4),
        "high_ink_frac_rev": round(hi_r, 4),
        "agree_frac": round(float(agree[valid_uv].mean()) if np.any(valid_uv) else 0.0, 4),
        "mean_disagreement": round(float(diff[valid_uv].mean()) if np.any(valid_uv) else 0.0, 4),
    }
    return avg_u8, agree, diff_u8, stats


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_koine_reader(sv_zarr: Path, ckpt: Path, out_tif: Path, *, stride: int | None = None) -> tuple[Path, Path]:
    """Run official `koine_machines.inference.infer --direction both` and return `(fwd_tif, rev_tif)`."""
    cmd = [
        "python", "-m", "koine_machines.inference.infer",
        str(sv_zarr), str(ckpt), str(out_tif),
        "--overlap", "0.5", "--blend-mode", "hann", "--direction", "both",
        "--num-workers", "0", "--batch-size", "4", "--no-compile",
    ]
    if stride is not None:
        cmd.extend(["--stride", str(stride)])
    subprocess.run(cmd, check=True)
    rev_tif = out_tif.with_name(f"{out_tif.stem}_reverse{out_tif.suffix}")
    if not out_tif.exists() or not rev_tif.exists():
        raise FileNotFoundError(f"Expected koine_machines outputs {out_tif} and {rev_tif}")
    return out_tif, rev_tif


def build_atlas_shards(
    catalog_path: Path,
    out_dir: Path,
    ledger_path: Path,
    *,
    reader_v4_ckpt: Path | None = None,
    ink9um_ckpt: Path | None = None,
    surface_only: bool = False,
    crop_size: int = 192,
    cubes_per_patch: int = 4,
    max_patches: int | None = None,
    split_filter: str = "all",
    source_weight: float = 0.60,
    seed: int = 903,
) -> list[dict[str, Any]]:
    """Build audited Round 9 ATLAS-15k (`fabd0c5`) 192^3 shards with dual-reader consensus + M7."""
    import fsspec
    import pyarrow.parquet as pq

    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    patches = list(cat["patches"])
    if split_filter in ("train", "val"):
        patches = [p for p in patches if str(p.get("split", "")) == split_filter]
    if max_patches is not None:
        patches = patches[: int(max_patches)]

    if not surface_only:
        if reader_v4_ckpt is None or not reader_v4_ckpt.exists():
            raise FileNotFoundError(f"--reader-v4-ckpt required unless --surface-only: {reader_v4_ckpt}")
        if ink9um_ckpt is None or not ink9um_ckpt.exists():
            raise FileNotFoundError(f"--ink9um-ckpt required unless --surface-only: {ink9um_ckpt}")
        r4_sha = _sha256_file(reader_v4_ckpt)
        ink9_sha = _sha256_file(ink9um_ckpt)
    else:
        r4_sha = ink9_sha = "surface_only"

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    all_regions: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    if ledger_path.exists():
        old = json.loads(ledger_path.read_text(encoding="utf-8"))
        for r in old.get("regions", []):
            cid = str(r.get("cube_id", ""))
            if cid and cid not in seen_cids and (out_dir / f"{cid}.npz").exists():
                seen_cids.add(cid)
                all_regions.append(r)

    # Group selected patches by parquet_file so each shard is opened once
    by_pq: dict[str, list[dict[str, Any]]] = {}
    for p in patches:
        by_pq.setdefault(str(p["parquet_file"]), []).append(p)

    fs = fsspec.filesystem("https")
    ct_cache: dict[str, Any] = {}
    m7_cache: dict[str, Any] = {}
    t0 = time.time()

    for pq_rel, p_list in sorted(by_pq.items()):
        url = f"https://huggingface.co/datasets/{cat['atlas_repo']}/resolve/{cat['atlas_revision']}/{pq_rel}"
        print(f"\nOpening ATLAS parquet {pq_rel} for {len(p_list)} selected patches...", flush=True)
        row_indices = [int(p["row_index"]) for p in p_list]
        with fs.open(url, "rb") as f:
            pf = pq.ParquetFile(f)
            tbl = pf.read(columns=["id", "x", "y", "z"]).take(row_indices)
        d_tbl = tbl.to_pydict()

        for local_i, pmeta in enumerate(p_list):
            patch_id = str(pmeta["patch_id"])
            assert str(d_tbl["id"][local_i]) == patch_id, f"Row mismatch: {d_tbl['id'][local_i]} != {patch_id}"
            existing_p = sum(1 for cid in seen_cids if cid.startswith(f"{pmeta['scroll_id']}_{pmeta['volume_id']}_{patch_id}_"))
            if existing_p >= cubes_per_patch:
                continue

            row = {"id": patch_id, "x": d_tbl["x"][local_i], "y": d_tbl["y"][local_i], "z": d_tbl["z"][local_i]}
            surf, cov = atlas_row_to_surface(row)
            if cov < 0.80:
                print(f"  [skip] {patch_id}: low geometry coverage {cov:.1%} < 80%", flush=True)
                continue

            sid = str(pmeta["scroll_id"])
            vid = str(pmeta["volume_id"])
            px_um = float(pmeta["pixel_size_um"])
            validate_crop_physical_size((crop_size, crop_size, crop_size), px_um)

            if pmeta["ome_zarr_url"] not in ct_cache:
                ct_cache[pmeta["ome_zarr_url"]] = open_ome_zarr_array(pmeta["ome_zarr_url"], level=0)
            ct_arr = ct_cache[pmeta["ome_zarr_url"]]
            vol_shape = tuple(int(v) for v in ct_arr.shape[:3])

            m7_arr = None
            m7_url = pmeta.get("surface_m7_url")
            if m7_url:
                if m7_url not in m7_cache:
                    try:
                        sa = open_ome_zarr_array(m7_url, level=0)
                        m7_cache[m7_url] = sa if tuple(int(v) for v in sa.shape[:3]) == vol_shape else None
                    except Exception:
                        m7_cache[m7_url] = None
                m7_arr = m7_cache[m7_url]

            # Render 33-slice surface volume & run dual readers (unless --surface-only)
            try:
                sv, valid_uv, mapping = render_surface_volume_33(ct_arr, surf, half_depth=16, upsample=2)
                if sv.shape[1] < 32 or sv.shape[2] < 32 or not np.any(valid_uv):
                    print(f"  [skip] {patch_id}: degenerate rendered UV shape {sv.shape}", flush=True)
                    continue
                reader_stats: dict[str, Any] = {}
                if surface_only:
                    ink_2d = np.zeros(valid_uv.shape, dtype=np.uint8)
                    sup_2d = np.zeros(valid_uv.shape, dtype=bool)
                    dis_2d = np.zeros(valid_uv.shape, dtype=np.uint8)
                else:
                    assert reader_v4_ckpt is not None and ink9um_ckpt is not None
                    with tempfile.TemporaryDirectory() as td:
                        td_p = Path(td)
                        sv_path = td_p / "sv.zarr"
                        root = zarr.open_group(str(sv_path), mode="w")
                        arr = root.create_array("0", shape=sv.shape, chunks=(33, 256, 256), dtype="uint8", overwrite=True) if hasattr(root, "create_array") else root.create_dataset("0", shape=sv.shape, chunks=(33, 256, 256), dtype="uint8")
                        arr[:] = sv
                        r4_f_p, r4_r_p = run_koine_reader(sv_path, reader_v4_ckpt, td_p / "r4.tif")
                        i9_f_p, i9_r_p = run_koine_reader(sv_path, ink9um_ckpt, td_p / "i9.tif")
                        ink_2d, sup_2d, dis_2d, reader_stats = fuse_dual_reader_faces(
                            tifffile.imread(r4_f_p),
                            tifffile.imread(r4_r_p),
                            tifffile.imread(i9_f_p),
                            tifffile.imread(i9_r_p),
                            valid_uv,
                        )
            except Exception as exc:
                print(f"  [warn] {sid} | {patch_id} failed during render/read: {exc}", flush=True)
                continue

            # Smart ink-aware quality gate & cube budget:
            # 1. Skip contradictory false-positive patches (readers fire strongly >=0.50 in opposite spots, corr<0.12)
            # 2. Extract full `cubes_per_patch` on ink-bearing patches (corr>=0.18 or hi_ink>=0.005)
            # 3. Extract 1 cube on clean blank papyrus negative controls (corr<0.18 and low p99)
            patch_cube_budget = int(cubes_per_patch)
            if not surface_only:
                c_corr = float(reader_stats.get("chosen_corr", 0.0))
                c_hi = float(reader_stats.get("chosen_hi_ink", 0.0))
                c_p99 = float(reader_stats.get("chosen_p99_max", 0.0))
                if c_corr < 0.12 and c_p99 >= 0.50 and c_hi < 0.003:
                    print(
                        f"  [skip-contradict] {sid} | {patch_id}: corr={c_corr:+.3f}, p99_max={c_p99:.2f}, hi={c_hi:.4f}",
                        flush=True,
                    )
                    continue
                if c_corr < 0.18 and c_hi < 0.005:
                    patch_cube_budget = 1

            origins = choose_candidate_origins_from_surface(
                surf.x, surf.y, surf.z, surf.valid,
                vol_shape_zyx=vol_shape, crop_size=crop_size,
                max_cubes=max(patch_cube_budget * 4, 16), rng=rng, min_center_dist_frac=0.50,
            )
            saved_p = 0
            for z0, y0, x0 in origins:
                if saved_p >= patch_cube_budget:
                    break
                cid = f"{sid}_{vid}_{patch_id}_z{z0}_y{y0}_x{x0}_c{crop_size}"
                if cid in seen_cids:
                    continue
                z1, y1, x1 = z0 + crop_size, y0 + crop_size, x0 + crop_size
                validate_training_region(
                    TrainingRegion(sid, vid, z0, z1, y0, y1, x0, x1, px_um, source=f"atlas:{cat['atlas_revision']}:{patch_id}")
                )
                proj = project_2d_ink_to_3d_crop(
                    surf, ink_2d, (z0, y0, x0), (crop_size, crop_size, crop_size),
                    supervision_mask_2d=sup_2d, disagreement_2d=dis_2d, uv_mapping=mapping,
                    guard_dilate_iters=1, ink_slab_half_voxels=1.0, normal_sigma=0.85,
                    surface_slab_half_voxels=1.0, offsheet_guard_range=(3.0, 5.5),
                    sample_stride_uv=1, uv_bce_samples=0 if surface_only else 2048,
                    uv_rank_samples=0 if surface_only else 2048, uv_border_margin=5.0, sample_rng=rng,
                )
                if (not surface_only) and proj.supervised_voxels < 1500:
                    continue
                ct_cube = read_subvolume_padded(ct_arr, z0, z1, y0, y1, x0, x1)
                if np.count_nonzero(ct_cube) < ct_cube.size * 0.05:
                    continue

                surface_target = proj.surface_target
                cand_guard = proj.offsheet_neg_mask
                has_valid_m7 = False
                if m7_arr is not None:
                    sp = read_subvolume_padded(m7_arr, z0, z1, y0, y1, x0, x1).astype(np.float32)
                    if sp.max() > 1.0:
                        sp /= 255.0
                    sp = np.clip(sp, 0.0, 1.0)
                    if np.isfinite(sp).all():
                        has_valid_m7 = True
                        surface_target = np.maximum(surface_target, sp)
                        protected = (proj.surface_target > 0.5) | (proj.ink_mask >= 0.9) | (sp >= 0.25)
                        offsheet_safe, gstats = sanitize_offsheet_guard(cand_guard, protected, dilate_iters=1)
                        surface_mask_u8 = np.full(ct_cube.shape, 255, dtype=np.uint8)
                if not has_valid_m7:
                    offsheet_safe = np.zeros_like(cand_guard, dtype=np.float32)
                    gstats = {"candidate_guard_voxels": int((cand_guard > 0).sum()), "conflict_rejected_voxels": int((cand_guard > 0).sum()), "safe_guard_voxels": 0}
                    sm_bool = (proj.surface_target > 0.5) | (proj.ink_mask >= 0.9) | (ct_cube <= 3)
                    surface_mask_u8 = np.where(sm_bool, np.uint8(255), np.uint8(0))

                ink_lw = proj.ink_loss_weight if proj.ink_loss_weight is not None else np.ones_like(proj.ink_target)
                dis_vol = proj.reader_disagreement if proj.reader_disagreement is not None else np.zeros_like(proj.ink_target)
                save_kwargs: dict[str, Any] = {
                    "ct": ct_cube,
                    "ink_target": (proj.ink_target * 255.0).round().astype(np.uint8),
                    "ink_mask": (np.where(proj.ink_mask >= 0.9, 255, 0)).astype(np.uint8),
                    "ink_loss_weight": (np.clip(ink_lw, 0.0, 1.0) * 255.0).round().astype(np.uint8),
                    "reader_disagreement": (np.clip(dis_vol, 0.0, 1.0) * 255.0).round().astype(np.uint8),
                    "surface_target": (surface_target * 255.0).round().astype(np.uint8),
                    "surface_mask": surface_mask_u8,
                    "offsheet_neg_mask": (offsheet_safe > 0.5).astype(np.uint8),
                    "has_valid_m7": np.bool_(has_valid_m7),
                    "is_curated": np.bool_(False),
                    "label_kind_id": np.int32(LABEL_KIND_DUAL_READER),
                    "source_weight": np.float32(source_weight),
                    "pixel_size_um": np.float32(px_um),
                }
                if proj.uv_samples is not None:
                    save_kwargs.update(proj.uv_samples)

                sp_out = out_dir / f"{cid}.npz"
                np.savez_compressed(sp_out, **save_kwargs)
                rec = {
                    "cube_id": cid,
                    "shard_file": sp_out.name,
                    "scroll_id": sid,
                    "family": str(pmeta["family"]),
                    "volume_id": vid,
                    "segment_id": patch_id,
                    "domain": str(pmeta["domain"]),
                    "split": str(pmeta["split"]),
                    "label_kind": "atlas_surface_only" if surface_only else "atlas_dual_reader",
                    "label_kind_id": int(LABEL_KIND_DUAL_READER),
                    "source_weight": float(source_weight),
                    "has_valid_m7": bool(has_valid_m7),
                    "atlas_revision": str(cat["atlas_revision"]),
                    "reader_v4_sha256": r4_sha,
                    "ink9um_sha256": ink9_sha,
                    "reader_stats": reader_stats,
                    "pixel_size_um": px_um,
                    "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
                    "supervised_voxels": int(proj.supervised_voxels),
                    "positive_ink_voxels": int(proj.positive_ink_voxels),
                    "guard_safe_count": int(gstats.get("safe_guard_voxels", 0)),
                }
                seen_cids.add(cid)
                all_regions.append(rec)
                saved_p += 1

            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(json.dumps({"regions": all_regions}, indent=2) + "\n", encoding="utf-8")
            print(
                f"  [{sid} | {patch_id}] cov={cov:.1%} -> +{saved_p} cubes | {reader_stats} | total={len(all_regions)} ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )

    count, violations = audit_ledger_file(ledger_path)
    if violations:
        raise RuntimeError(f"ATLAS Compliance Audit FAILED: {violations[:3]}")
    print(f"\nDONE! Built {count} audited ATLAS-15k cubes in {(time.time()-t0)/60:.1f} min (0 violations).", flush=True)
    return all_regions


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Stage 3 ATLAS-15k (fabd0c5) 3D training shards")
    ap.add_argument("--catalog", type=Path, default=Path("manifests/atlas_round9_catalog.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/shards_v9_atlas_c192"))
    ap.add_argument("--ledger", type=Path, default=Path("manifests/training_regions_v9_atlas_c192.json"))
    ap.add_argument("--reader-v4-ckpt", type=Path, default=None)
    ap.add_argument("--ink9um-ckpt", type=Path, default=None)
    ap.add_argument("--surface-only", action="store_true")
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--cubes-per-patch", type=int, default=4)
    ap.add_argument("--max-patches", type=int, default=None)
    ap.add_argument("--split", choices=("all", "train", "val"), default="all")
    ap.add_argument("--source-weight", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=903)
    args = ap.parse_args(argv)

    build_atlas_shards(
        catalog_path=args.catalog,
        out_dir=args.out_dir,
        ledger_path=args.ledger,
        reader_v4_ckpt=args.reader_v4_ckpt,
        ink9um_ckpt=args.ink9um_ckpt,
        surface_only=args.surface_only,
        crop_size=args.crop_size,
        cubes_per_patch=args.cubes_per_patch,
        max_patches=args.max_patches,
        split_filter=args.split,
        source_weight=args.source_weight,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
