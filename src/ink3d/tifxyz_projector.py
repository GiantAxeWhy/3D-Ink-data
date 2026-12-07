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
    """Load a 2D ink label or ink-detection TIFF memory-efficiently (keeps uint8 for huge scans)."""
    arr = tifffile.imread(io.BytesIO(_read_bytes(uri, timeout=timeout)))
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint8:
        return arr  # Keep uint8 (4x lower RAM on 200k-px segments); normalized on crop slice!
    arr = arr.astype(np.float32)
    if arr.max() > 1.0:
        denom = 65535.0 if arr.max() > 255.0 else 255.0
        arr = arr / denom
    return np.clip(arr, 0.0, 1.0)


def compute_grid_normals(surface: TifXYZSurface) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate unit surface normals `(nx, ny, nz)` at every valid `tifxyz` grid cell."""
    pts = np.stack([surface.x, surface.y, surface.z], axis=-1)  # (Hg, Wg, 3)
    # Central finite differences along grid rows (dv) and cols (du)
    dv = np.zeros_like(pts)
    du = np.zeros_like(pts)
    dv[1:-1] = 0.5 * (pts[2:] - pts[:-2])
    dv[0] = pts[1] - pts[0]
    dv[-1] = pts[-1] - pts[-2]
    du[:, 1:-1] = 0.5 * (pts[:, 2:] - pts[:, :-2])
    du[:, 0] = pts[:, 1] - pts[:, 0]
    du[:, -1] = pts[:, -1] - pts[:, -2]

    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    good = (norm[..., 0] > 1e-6) & surface.valid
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
    ink_slab_half_voxels: float = 1.5,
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
    - `ink_target`: sheet-localized 3D ink probability within `±ink_slab_half_voxels` of recto.
    - `ink_mask`: non-zero only on supervised recto voxels (and optional off-sheet negative guard).
    - `surface_target`: crisp 3D recto sheet mask within `±surface_slab_half_voxels`.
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
    nx, _ = _bilinear_sample_masked(nx_g, surface.valid, gy, gx)
    ny, _ = _bilinear_sample_masked(ny_g, surface.valid, gy, gx)
    nz, _ = _bilinear_sample_masked(nz_g, surface.valid, gy, gx)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

    # Flatten valid surface points that fall inside the padded crop
    in_crop = (
        ok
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
    ink_raw = ink_2d[vv[in_crop], uu[in_crop]]
    ink_f = (ink_raw.astype(np.float32) / 255.0) if ink_raw.dtype == np.uint8 else ink_raw.astype(np.float32, copy=False)

    def _splat_offsets(offsets: np.ndarray, values: np.ndarray | None, target_arr: np.ndarray, count_arr: np.ndarray | None) -> None:
        for off in offsets:
            zi = np.rint(pz_f + off * nz_f).astype(np.int32)
            yi = np.rint(py_f + off * ny_f).astype(np.int32)
            xi = np.rint(px_f + off * nx_f).astype(np.int32)
            inside = (zi >= 0) & (zi < D) & (yi >= 0) & (yi < H) & (xi >= 0) & (xi < W)
            if not np.any(inside):
                continue
            zi, yi, xi = zi[inside], yi[inside], xi[inside]
            if values is not None:
                np.add.at(target_arr, (zi, yi, xi), values[inside])
            else:
                target_arr[zi, yi, xi] = 1.0
            if count_arr is not None:
                np.add.at(count_arr, (zi, yi, xi), 1.0)

    # 1. Sheet-localized ink slab along surface normal
    ink_offsets = np.linspace(-ink_slab_half_voxels, ink_slab_half_voxels, num=max(3, int(round(2 * ink_slab_half_voxels)) + 1))
    _splat_offsets(ink_offsets, ink_f, ink_sum, ink_cnt)

    # 2. Tight recto surface slab
    surf_offsets = np.linspace(-surface_slab_half_voxels, surface_slab_half_voxels, num=3)
    _splat_offsets(surf_offsets, None, surf_mask, None)

    # 3. Off-sheet anti-bleeding negative guard (never overrides on-sheet supervised voxels)
    if offsheet_guard_range[1] > offsheet_guard_range[0]:
        pos_offs = np.linspace(offsheet_guard_range[0], offsheet_guard_range[1], num=3)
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
