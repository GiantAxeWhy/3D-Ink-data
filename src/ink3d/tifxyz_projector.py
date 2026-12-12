"""Project 2D segment ink masks and meshes (`tifxyz`) into native 3D CT voxel space.

Vesuvius `tifxyz` convention (verified from live S3 `meta.json`):
- Directory contains `meta.json`, `x.tif`, `y.tif`, `z.tif`.
- `x.tif`, `y.tif`, `z.tif` are float32 2D grids of shape `(H_grid, W_grid)` storing
  target-volume voxel coordinates `(x, y, z)` at grid scale `scale = [scale_y, scale_x]`
  (typically `[0.05, 0.05]`, i.e., 1/20 of the rendered 2D ink TIFF resolution).
- Invalid grid entries have `(x <= 0 and y <= 0 and z <= 0)` or non-finite values.
"""

from __future__ import annotations

import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile


@dataclass
class TifXYZSurface:
    x: np.ndarray  # (Hg, Wg) float32
    y: np.ndarray  # (Hg, Wg) float32
    z: np.ndarray  # (Hg, Wg) float32
    valid: np.ndarray  # (Hg, Wg) bool
    scale_y: float
    scale_x: float
    bbox_xyz: tuple[tuple[float, float, float], tuple[float, float, float]]
    meta: dict[str, Any]

    @property
    def grid_shape(self) -> tuple[int, int]:
        return (int(self.x.shape[0]), int(self.x.shape[1]))


def _read_bytes(uri: str | Path, timeout: int = 60) -> bytes:
    uri_str = str(uri)
    if uri_str.startswith(("http://", "https://")):
        import requests

        resp = requests.get(uri_str, timeout=timeout)
        resp.raise_for_status()
        return resp.content
    return Path(uri_str).read_bytes()


def load_tifxyz(dir_uri: str | Path, timeout: int = 60) -> TifXYZSurface:
    """Load `meta.json`, `x.tif`, `y.tif`, `z.tif` from a local directory or HTTPS URL."""
    base = str(dir_uri).rstrip("/")
    meta = json.loads(_read_bytes(f"{base}/meta.json", timeout=timeout).decode("utf-8"))
    x = tifffile.imread(io.BytesIO(_read_bytes(f"{base}/x.tif", timeout=timeout))).astype(np.float32)
    y = tifffile.imread(io.BytesIO(_read_bytes(f"{base}/y.tif", timeout=timeout))).astype(np.float32)
    z = tifffile.imread(io.BytesIO(_read_bytes(f"{base}/z.tif", timeout=timeout))).astype(np.float32)

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & ((x > 0.0) | (y > 0.0) | (z > 0.0))
    )
    scale = meta.get("scale", [0.05, 0.05])
    scale_y = float(scale[0])
    scale_x = float(scale[1]) if len(scale) > 1 else scale_y

    if "bbox" in meta and len(meta["bbox"]) == 2:
        b0, b1 = meta["bbox"]
        bbox_xyz = ((float(b0[0]), float(b0[1]), float(b0[2])), (float(b1[0]), float(b1[1]), float(b1[2])))
    elif np.any(valid):
        bbox_xyz = (
            (float(x[valid].min()), float(y[valid].min()), float(z[valid].min())),
            (float(x[valid].max()), float(y[valid].max()), float(z[valid].max())),
        )
    else:
        bbox_xyz = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    return TifXYZSurface(
        x=x,
        y=y,
        z=z,
        valid=valid,
        scale_y=scale_y,
        scale_x=scale_x,
        bbox_xyz=bbox_xyz,
        meta=meta,
    )


def load_ink_map_2d(uri: str | Path, timeout: int = 120) -> np.ndarray:
    """Load a 2D ink label or ink-detection TIFF memory-efficiently (keeps uint8 in [0, 255])."""
    arr = tifffile.imread(io.BytesIO(_read_bytes(uri, timeout=timeout)))
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint8:
        # Guard against {0, 1} binary uint8 masks being divided by 255 later
        if arr.size > 0 and int(arr.max()) <= 1:
            return (arr * np.uint8(255)).astype(np.uint8, copy=False)
        return arr  # Keep uint8 (4x lower RAM on 200k-px segments); normalized on crop slice!
    arr = arr.astype(np.float32)
    if arr.size > 0 and arr.max() > 1.0:
        denom = 65535.0 if arr.max() > 255.0 else 255.0
        arr = arr / denom
    return np.clip(arr, 0.0, 1.0)


def _read_2d_zarr_downsampled(zarr_arr: Any, downsample: int = 1, row_chunk: int = 4096) -> np.ndarray:
    """Read a 2D Zarr array in horizontal strips with optional integer striding to cap peak RAM."""
    H, W = int(zarr_arr.shape[0]), int(zarr_arr.shape[1])
    ds = max(1, int(downsample))
    out_h = (H + ds - 1) // ds
    out_w = (W + ds - 1) // ds
    out = np.empty((out_h, out_w), dtype=zarr_arr.dtype)
    step = max(ds, (row_chunk // ds) * ds)
    dst_r = 0
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step)
        strip = np.asarray(zarr_arr[r0:r1:ds, ::ds])
        out[dst_r : dst_r + strip.shape[0], : strip.shape[1]] = strip
        dst_r += strip.shape[0]
    return out


def load_curated_ink_label_2d(
    ink_zarr_url: str | Path,
    supervision_zarr_url: str | Path | None = None,
    *,
    downsample: int | None = None,
    max_uncompressed_pixels: int = 120_000_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load official curated human-marked `inklabels.zarr` + `supervision.zarr` pair.

    Returns `(ink_u8, supervision_bool_or_none)` where `ink_u8` is normalized to `{0, 255}` uint8
    (auto-promoting `{0, 1}` masks) and `supervision` is a boolean array of identical shape where
    `True` marks explicitly human-supervised pixels.
    """
    from ink3d.zarr_io import open_ome_zarr_array

    ink_arr = open_ome_zarr_array(ink_zarr_url, level=0)
    H, W = int(ink_arr.shape[0]), int(ink_arr.shape[1])
    if downsample is None:
        total_px = H * W
        if total_px <= max_uncompressed_pixels:
            ds = 1
        elif total_px <= max_uncompressed_pixels * 4:
            ds = 2
        else:
            ds = 4
    else:
        ds = max(1, int(downsample))

    ink_raw = _read_2d_zarr_downsampled(ink_arr, downsample=ds)
    if ink_raw.ndim == 3:
        ink_raw = ink_raw[..., 0]
    if ink_raw.dtype == np.uint8:
        if ink_raw.size > 0 and int(ink_raw.max()) <= 1:
            ink_u8 = (ink_raw * np.uint8(255)).astype(np.uint8, copy=False)
        else:
            ink_u8 = ink_raw
    else:
        ink_f = ink_raw.astype(np.float32)
        if ink_f.size > 0 and float(ink_f.max()) > 1.0:
            ink_f = ink_f / (65535.0 if float(ink_f.max()) > 255.0 else 255.0)
        ink_u8 = np.rint(np.clip(ink_f, 0.0, 1.0) * 255.0).astype(np.uint8)

    sup_mask: np.ndarray | None = None
    if supervision_zarr_url:
        sup_arr = open_ome_zarr_array(supervision_zarr_url, level=0)
        sup_raw = _read_2d_zarr_downsampled(sup_arr, downsample=ds)
        if sup_raw.ndim == 3:
            sup_raw = sup_raw[..., 0]
        if sup_raw.shape != ink_u8.shape:
            # Align defensively if pyramid rounding differed by 1 px
            min_h = min(sup_raw.shape[0], ink_u8.shape[0])
            min_w = min(sup_raw.shape[1], ink_u8.shape[1])
            ink_u8 = ink_u8[:min_h, :min_w]
            sup_raw = sup_raw[:min_h, :min_w]
        sup_mask = sup_raw > 0
    return ink_u8, sup_mask


def load_dual_reader_consensus_2d(
    primary_url: str | Path,
    secondary_url: str | Path | None = None,
    *,
    low_thr: float = 0.28,
    high_thr: float = 0.62,
    max_disagreement: float = 0.22,
    timeout: int = 120,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load 2D dual-reader ink maps (`reader-v4` + `argus-v3`) and build an agreement mask.

    Pixels where both readers agree (both confident ink, both confident background, or within
    `max_disagreement`) receive their averaged probability and `supervision = True`. Pixels
    where the two readers strongly disagree are masked out (`supervision = False`) so teacher
    hallucinations are not distilled into the 3D student.
    """
    p1 = load_ink_map_2d(primary_url, timeout=timeout)
    if not secondary_url:
        return p1, None
    p2 = load_ink_map_2d(secondary_url, timeout=timeout)
    if p1.shape != p2.shape:
        return p1, None

    if p1.dtype == np.uint8 and p2.dtype == np.uint8:
        lo_u8 = int(round(low_thr * 255.0))
        hi_u8 = int(round(high_thr * 255.0))
        diff_u8 = int(round(max_disagreement * 255.0))
        avg = ((p1.astype(np.uint16) + p2.astype(np.uint16)) >> 1).astype(np.uint8)
        diff = np.abs(p1.astype(np.int16) - p2.astype(np.int16))
        agree = ((p1 >= hi_u8) & (p2 >= hi_u8)) | ((p1 <= lo_u8) & (p2 <= lo_u8)) | (diff <= diff_u8)
        return avg, agree

    p1_f = (p1.astype(np.float32) / 255.0) if p1.dtype == np.uint8 else p1.astype(np.float32)
    p2_f = (p2.astype(np.float32) / 255.0) if p2.dtype == np.uint8 else p2.astype(np.float32)
    avg_f = 0.5 * (p1_f + p2_f)
    agree = ((p1_f >= high_thr) & (p2_f >= high_thr)) | ((p1_f <= low_thr) & (p2_f <= low_thr)) | (np.abs(p1_f - p2_f) <= max_disagreement)
    return np.rint(np.clip(avg_f, 0.0, 1.0) * 255.0).astype(np.uint8), agree


def compute_grid_normals(surface: TifXYZSurface) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate unit surface normals `(nx, ny, nz)` using validity-aware finite differences.

    Avoids differencing across invalid `(0, 0, 0)` mesh holes/borders, preventing 45-degree
    normal tilts near segment edges and tears.
    """
    pts = np.stack([surface.x, surface.y, surface.z], axis=-1)  # (Hg, Wg, 3)
    v = surface.valid
    Hg, Wg = v.shape

    dv = np.zeros_like(pts)
    has_dv = np.zeros((Hg, Wg), dtype=bool)
    if Hg >= 2:
        # Central difference where both row neighbors are valid
        if Hg >= 3:
            cen_v = v[:-2] & v[2:]
            dv[1:-1][cen_v] = 0.5 * (pts[2:][cen_v] - pts[:-2][cen_v])
            has_dv[1:-1] |= cen_v
        # One-sided forward fallback where (r, r+1) valid and central unavailable
        fwd_v = v[:-1] & v[1:] & (~has_dv[:-1])
        dv[:-1][fwd_v] = pts[1:][fwd_v] - pts[:-1][fwd_v]
        has_dv[:-1] |= fwd_v
        # One-sided backward fallback where (r-1, r) valid and still unavailable
        bwd_v = v[:-1] & v[1:] & (~has_dv[1:])
        dv[1:][bwd_v] = pts[1:][bwd_v] - pts[:-1][bwd_v]
        has_dv[1:] |= bwd_v

    du = np.zeros_like(pts)
    has_du = np.zeros((Hg, Wg), dtype=bool)
    if Wg >= 2:
        if Wg >= 3:
            cen_u = v[:, :-2] & v[:, 2:]
            du[:, 1:-1][cen_u] = 0.5 * (pts[:, 2:][cen_u] - pts[:, :-2][cen_u])
            has_du[:, 1:-1] |= cen_u
        fwd_u = v[:, :-1] & v[:, 1:] & (~has_du[:, :-1])
        du[:, :-1][fwd_u] = pts[:, 1:][fwd_u] - pts[:, :-1][fwd_u]
        has_du[:, :-1] |= fwd_u
        bwd_u = v[:, :-1] & v[:, 1:] & (~has_du[:, 1:])
        du[:, 1:][bwd_u] = pts[:, 1:][bwd_u] - pts[:, :-1][bwd_u]
        has_du[:, 1:] |= bwd_u

    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    good = (norm[..., 0] > 1e-6) & v & has_du & has_dv
    n_unit = np.zeros_like(n)
    n_unit[good] = n[good] / norm[good]
    return n_unit[..., 0], n_unit[..., 1], n_unit[..., 2]


def _bilinear_sample_masked(
    grid: np.ndarray,
    valid: np.ndarray,
    gy: np.ndarray,
    gx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly interpolate `grid` at fractional `(gy, gx)` only where all 4 corners are valid."""
    H, W = grid.shape
    y0 = np.floor(gy).astype(np.int32)
    x0 = np.floor(gx).astype(np.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    in_bounds = (y0 >= 0) & (x0 >= 0) & (y1 < H) & (x1 < W)
    y0c = np.clip(y0, 0, H - 1)
    y1c = np.clip(y1, 0, H - 1)
    x0c = np.clip(x0, 0, W - 1)
    x1c = np.clip(x1, 0, W - 1)

    v00 = valid[y0c, x0c]
    v01 = valid[y0c, x1c]
    v10 = valid[y1c, x0c]
    v11 = valid[y1c, x1c]
    ok = in_bounds & v00 & v01 & v10 & v11

    wy = (gy - y0).astype(np.float32)
    wx = (gx - x0).astype(np.float32)
    val = (
        grid[y0c, x0c] * (1.0 - wy) * (1.0 - wx)
        + grid[y0c, x1c] * (1.0 - wy) * wx
        + grid[y1c, x0c] * wy * (1.0 - wx)
        + grid[y1c, x1c] * wy * wx
    )
    return val, ok


@dataclass
class ProjectedCropTargets:
    ink_target: np.ndarray  # (D, H, W) float32 in [0, 1]
    ink_mask: np.ndarray  # (D, H, W) float32 weight/supervision mask in [0, 1]
    surface_target: np.ndarray  # (D, H, W) float32 in [0, 1]
    offsheet_neg_mask: np.ndarray  # (D, H, W) float32 mask for inter-sheet anti-bleeding negatives
    supervised_voxels: int
    positive_ink_voxels: int


def project_2d_ink_to_3d_crop(
    surface: TifXYZSurface,
    ink_2d: np.ndarray,
    crop_origin_zyx: tuple[int, int, int],
    crop_shape_zyx: tuple[int, int, int],
    *,
    supervision_mask_2d: np.ndarray | None = None,
    ink_slab_half_voxels: float = 1.0,
    surface_slab_half_voxels: float = 1.0,
    offsheet_guard_range: tuple[float, float] = (3.0, 5.5),
    offsheet_guard_weight: float = 0.35,
    ink_positive_threshold: float = 0.5,
    sample_stride_uv: int | None = None,
) -> ProjectedCropTargets:
    """Splat a 2D ink map aligned to `surface` into a single 3D crop `[z0:z1, y0:y1, x0:x1]`.

    Only `(v, u)` surface samples whose coarse `tifxyz` bounding neighborhood intersects the
    requested 3D crop are interpolated, making projection fast even for huge 2D segments.

    Produces:
    - `ink_target`: center-weighted sheet-localized 3D ink probability within `±ink_slab_half_voxels`
      of recto, guaranteed to include center offset `0.0` (no round-to-even center hole!).
    - `ink_mask`: non-zero only on supervised recto voxels (strictly respecting `supervision_mask_2d`
      when provided so unannotated papyrus is never treated as 0) and off-sheet negative guard.
    - `surface_target`: crisp 3D recto sheet mask within `±surface_slab_half_voxels` (from all valid
      mesh cells, regardless of ink supervision).
    - `offsheet_neg_mask`: voxels at `±[3.0, 5.5]` voxels off the recto surface along local normal,
      explicitly teaching the network not to bleed ink onto neighboring papyrus sheets.
    """
    z0, y0, x0 = crop_origin_zyx
    D, H, W = crop_shape_zyx
    z1, y1, x1 = z0 + D, y0 + H, x0 + W
    pad = max(ink_slab_half_voxels, offsheet_guard_range[1]) + 3.0

    # Coarse grid pre-filter: find grid cells near the 3D crop
    near = (
        surface.valid
        & (surface.z >= z0 - pad) & (surface.z <= z1 + pad)
        & (surface.y >= y0 - pad) & (surface.y <= y1 + pad)
        & (surface.x >= x0 - pad) & (surface.x <= x1 + pad)
    )

    ink_sum = np.zeros((D, H, W), dtype=np.float32)
    ink_cnt = np.zeros((D, H, W), dtype=np.float32)
    surf_mask = np.zeros((D, H, W), dtype=np.float32)
    offsheet_mask = np.zeros((D, H, W), dtype=np.float32)

    if not np.any(near):
        return ProjectedCropTargets(
            ink_target=ink_sum,
            ink_mask=ink_cnt,
            surface_target=surf_mask,
            offsheet_neg_mask=offsheet_mask,
            supervised_voxels=0,
            positive_ink_voxels=0,
        )

    gy_idx, gx_idx = np.nonzero(near)
    gy_min, gy_max = max(0, int(gy_idx.min()) - 1), min(surface.x.shape[0] - 1, int(gy_idx.max()) + 1)
    gx_min, gx_max = max(0, int(gx_idx.min()) - 1), min(surface.x.shape[1] - 1, int(gx_idx.max()) + 1)

    H_ink, W_ink = ink_2d.shape
    # Map tifxyz grid window back to 2D ink pixel indices
    inv_sy = (H_ink - 1) / max(1.0, float(surface.x.shape[0] - 1)) if surface.scale_y <= 0 else (1.0 / surface.scale_y)
    inv_sx = (W_ink - 1) / max(1.0, float(surface.x.shape[1] - 1)) if surface.scale_x <= 0 else (1.0 / surface.scale_x)

    # If the ink TIFF resolution differs slightly from 1/scale, map smoothly across grid extent
    eff_sy = (surface.x.shape[0] - 1) / max(1.0, float(H_ink - 1))
    eff_sx = (surface.x.shape[1] - 1) / max(1.0, float(W_ink - 1))
    # Use scale when close to nominal (within 5%), else fit exact image extent
    sy = surface.scale_y if abs(surface.scale_y - eff_sy) / max(eff_sy, 1e-6) < 0.05 else eff_sy
    sx = surface.scale_x if abs(surface.scale_x - eff_sx) / max(eff_sx, 1e-6) < 0.05 else eff_sx

    v_start = max(0, int(np.floor(gy_min / max(sy, 1e-6))))
    v_end = min(H_ink, int(np.ceil((gy_max + 1) / max(sy, 1e-6))))
    u_start = max(0, int(np.floor(gx_min / max(sx, 1e-6))))
    u_end = min(W_ink, int(np.ceil((gx_max + 1) / max(sx, 1e-6))))

    # Auto-pick UV stride so high-res (e.g. 2.4 um) ink maps project at ~2 samples per
    # target 3D voxel instead of wasting 16x compute on identical voxel bins.
    if sample_stride_uv is None:
        ratio = surface.scale_y / max(sy, 1e-6)
        stride_uv = max(1, int(round(ratio / 2.0)))
    else:
        stride_uv = max(1, int(sample_stride_uv))

    vs = np.arange(v_start, v_end, stride_uv, dtype=np.int32)
    us = np.arange(u_start, u_end, stride_uv, dtype=np.int32)
    if vs.size == 0 or us.size == 0:
        return ProjectedCropTargets(ink_sum, ink_cnt, surf_mask, offsheet_mask, 0, 0)

    vv, uu = np.meshgrid(vs, us, indexing="ij")
    gy = vv.astype(np.float32) * sy
    gx = uu.astype(np.float32) * sx

    px, ok_x = _bilinear_sample_masked(surface.x, surface.valid, gy, gx)
    py, ok_y = _bilinear_sample_masked(surface.y, surface.valid, gy, gx)
    pz, ok_z = _bilinear_sample_masked(surface.z, surface.valid, gy, gx)
    ok = ok_x & ok_y & ok_z

    if not np.any(ok):
        return ProjectedCropTargets(ink_sum, ink_cnt, surf_mask, offsheet_mask, 0, 0)

    nx_g, ny_g, nz_g = compute_grid_normals(surface)
    valid_n = surface.valid & ((nx_g * nx_g + ny_g * ny_g + nz_g * nz_g) > 0.25)
    nx, ok_nx = _bilinear_sample_masked(nx_g, valid_n, gy, gx)
    ny, ok_ny = _bilinear_sample_masked(ny_g, valid_n, gy, gx)
    nz, ok_nz = _bilinear_sample_masked(nz_g, valid_n, gy, gx)
    n_len_raw = np.sqrt(nx * nx + ny * ny + nz * nz)
    ok_n = ok_nx & ok_ny & ok_nz & (n_len_raw > 1e-4)
    n_len = np.where(ok_n, n_len_raw, 1.0)
    nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

    # Flatten valid surface points that fall inside the padded crop
    in_crop = (
        ok
        & ok_n
        & (pz >= z0 - pad) & (pz < z1 + pad)
        & (py >= y0 - pad) & (py < y1 + pad)
        & (px >= x0 - pad) & (px < x1 + pad)
    )
    if not np.any(in_crop):
        return ProjectedCropTargets(ink_sum, ink_cnt, surf_mask, offsheet_mask, 0, 0)

    pz_f = pz[in_crop] - z0
    py_f = py[in_crop] - y0
    px_f = px[in_crop] - x0
    nz_f = nz[in_crop]
    ny_f = ny[in_crop]
    nx_f = nx[in_crop]
    vv_f = vv[in_crop]
    uu_f = uu[in_crop]
    ink_raw = ink_2d[vv_f, uu_f]
    ink_f = (ink_raw.astype(np.float32) / 255.0) if ink_raw.dtype == np.uint8 else ink_raw.astype(np.float32, copy=False)

    if supervision_mask_2d is not None:
        sup_f = supervision_mask_2d[vv_f, uu_f] > 0
    else:
        sup_f = None

    def _splat_offsets(
        offsets: np.ndarray,
        values: np.ndarray | None,
        target_arr: np.ndarray,
        count_arr: np.ndarray | None,
        *,
        point_mask: np.ndarray | None = None,
        offset_weights: np.ndarray | None = None,
    ) -> None:
        if point_mask is not None:
            if not np.any(point_mask):
                return
            pz_p, py_p, px_p = pz_f[point_mask], py_f[point_mask], px_f[point_mask]
            nz_p, ny_p, nx_p = nz_f[point_mask], ny_f[point_mask], nx_f[point_mask]
            vals_p = values[point_mask] if values is not None else None
        else:
            pz_p, py_p, px_p = pz_f, py_f, px_f
            nz_p, ny_p, nx_p = nz_f, ny_f, nx_f
            vals_p = values

        for idx_off, off in enumerate(offsets):
            w_off = float(offset_weights[idx_off]) if offset_weights is not None else 1.0
            zi = np.rint(pz_p + off * nz_p).astype(np.int32)
            yi = np.rint(py_p + off * ny_p).astype(np.int32)
            xi = np.rint(px_p + off * nx_p).astype(np.int32)
            inside = (zi >= 0) & (zi < D) & (yi >= 0) & (yi < H) & (xi >= 0) & (xi < W)
            if not np.any(inside):
                continue
            zi, yi, xi = zi[inside], yi[inside], xi[inside]
            if vals_p is not None:
                np.add.at(target_arr, (zi, yi, xi), vals_p[inside] * w_off)
            else:
                target_arr[zi, yi, xi] = 1.0
            if count_arr is not None:
                np.add.at(count_arr, (zi, yi, xi), w_off)

    # 1. Center-inclusive weighted sheet-localized ink slab along surface normal (step <= 0.5 vox,
    #    always odd count so offset 0.0 is strictly included — fixes round-to-even center holes!)
    n_ink_half = max(1, int(round(ink_slab_half_voxels / 0.5))) if ink_slab_half_voxels > 0 else 0
    ink_offsets = (
        np.linspace(-ink_slab_half_voxels, ink_slab_half_voxels, num=2 * n_ink_half + 1)
        if n_ink_half > 0
        else np.array([0.0], dtype=np.float32)
    )
    sigma_n = max(0.65 * ink_slab_half_voxels, 0.5)
    ink_weights = np.exp(-0.5 * (ink_offsets / sigma_n) ** 2).astype(np.float32)
    _splat_offsets(ink_offsets, ink_f, ink_sum, ink_cnt, point_mask=sup_f, offset_weights=ink_weights)

    # 2. Tight center-inclusive recto surface slab (projected from ALL valid mesh points)
    n_surf_half = max(1, int(round(surface_slab_half_voxels / 0.5))) if surface_slab_half_voxels > 0 else 0
    surf_offsets = (
        np.linspace(-surface_slab_half_voxels, surface_slab_half_voxels, num=2 * n_surf_half + 1)
        if n_surf_half > 0
        else np.array([0.0], dtype=np.float32)
    )
    _splat_offsets(surf_offsets, None, surf_mask, None)

    # 3. Off-sheet anti-bleeding negative guard (never overrides on-sheet supervised or surface voxels)
    if offsheet_guard_range[1] > offsheet_guard_range[0]:
        pos_offs = np.linspace(offsheet_guard_range[0], offsheet_guard_range[1], num=4)
        guard_offs = np.concatenate([-pos_offs, pos_offs])
        _splat_offsets(guard_offs, None, offsheet_mask, None)

    on_sheet = ink_cnt > 0
    ink_target = np.zeros_like(ink_sum)
    ink_target[on_sheet] = ink_sum[on_sheet] / ink_cnt[on_sheet]

    # Clear off-sheet guard anywhere an on-sheet surface exists (important for tight wraps)
    offsheet_clean = (offsheet_mask > 0) & (~on_sheet) & (surf_mask <= 0)
    offsheet_final = offsheet_clean.astype(np.float32)

    ink_mask = np.zeros_like(ink_sum)
    ink_mask[on_sheet] = 1.0
    ink_mask[offsheet_clean] = float(offsheet_guard_weight)

    supervised_voxels = int(on_sheet.sum())
    positive_ink_voxels = int(((ink_target >= ink_positive_threshold) & on_sheet).sum())

    return ProjectedCropTargets(
        ink_target=ink_target,
        ink_mask=ink_mask,
        surface_target=surf_mask,
        offsheet_neg_mask=offsheet_final,
        supervised_voxels=supervised_voxels,
        positive_ink_voxels=positive_ink_voxels,
    )
