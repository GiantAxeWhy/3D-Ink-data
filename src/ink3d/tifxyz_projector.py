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


@dataclass(frozen=True)
class UVGridMapping:
    """Authoritative affine mapping from (possibly downsampled) 2D label `(v, u)` to `tifxyz` grid `(gy, gx)`.

    Resolves the original full-resolution `(orig_h, orig_w)` -> `tifxyz` scale ONCE and preserves
    exact `v_orig = v_ds * downsample`, `u_orig = u_ds * downsample`, eliminating downsampling
    coordinate drift (previously up to 3.46 voxels when decimated arrays triggered the 5% extent heuristic).
    """

    orig_h: int
    orig_w: int
    orig_sy: float
    orig_sx: float
    downsample: int = 1

    @property
    def eff_sy(self) -> float:
        return self.orig_sy * float(self.downsample)

    @property
    def eff_sx(self) -> float:
        return self.orig_sx * float(self.downsample)

    def uv_to_grid(self, v_ds: np.ndarray, u_ds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_orig = v_ds.astype(np.float32) * float(self.downsample)
        u_orig = u_ds.astype(np.float32) * float(self.downsample)
        return v_orig * np.float32(self.orig_sy), u_orig * np.float32(self.orig_sx)

    def grid_to_uv_bounds(
        self,
        gy_min: int,
        gy_max: int,
        gx_min: int,
        gx_max: int,
        ds_h: int,
        ds_w: int,
    ) -> tuple[int, int, int, int]:
        v_start = max(0, int(np.floor(gy_min / max(self.eff_sy, 1e-6))))
        v_end = min(ds_h, int(np.ceil((gy_max + 1) / max(self.eff_sy, 1e-6))))
        u_start = max(0, int(np.floor(gx_min / max(self.eff_sx, 1e-6))))
        u_end = min(ds_w, int(np.ceil((gx_max + 1) / max(self.eff_sx, 1e-6))))
        return v_start, v_end, u_start, u_end

    def to_dict(self) -> dict[str, Any]:
        return {
            "orig_h": int(self.orig_h),
            "orig_w": int(self.orig_w),
            "orig_sy": float(self.orig_sy),
            "orig_sx": float(self.orig_sx),
            "downsample": int(self.downsample),
        }

    @classmethod
    def from_surface_and_shape(
        cls,
        surface: TifXYZSurface,
        orig_h: int,
        orig_w: int,
        downsample: int = 1,
    ) -> "UVGridMapping":
        eff_sy = (surface.x.shape[0] - 1) / max(1.0, float(orig_h - 1))
        eff_sx = (surface.x.shape[1] - 1) / max(1.0, float(orig_w - 1))
        sy = surface.scale_y if abs(surface.scale_y - eff_sy) / max(eff_sy, 1e-6) < 0.05 else eff_sy
        sx = surface.scale_x if abs(surface.scale_x - eff_sx) / max(eff_sx, 1e-6) < 0.05 else eff_sx
        return cls(orig_h=int(orig_h), orig_w=int(orig_w), orig_sy=float(sy), orig_sx=float(sx), downsample=max(1, int(downsample)))


def load_curated_ink_label_2d(
    ink_zarr_url: str | Path,
    supervision_zarr_url: str | Path | None = None,
    *,
    downsample: int | None = None,
    max_uncompressed_pixels: int = 120_000_000,
    return_meta: bool = False,
) -> tuple[Any, ...]:
    """Load official curated human-marked `inklabels.zarr` + `supervision.zarr` pair.

    Returns `(ink_u8, supervision_bool_or_none)` (or `(ink_u8, sup, meta)` when `return_meta=True`)
    where `meta` preserves exact `orig_h`, `orig_w`, and `downsample` for zero-drift `UVGridMapping`.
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
            min_h = min(sup_raw.shape[0], ink_u8.shape[0])
            min_w = min(sup_raw.shape[1], ink_u8.shape[1])
            ink_u8 = ink_u8[:min_h, :min_w]
            sup_raw = sup_raw[:min_h, :min_w]
        sup_mask = sup_raw > 0
    meta = {"orig_h": H, "orig_w": W, "downsample": ds}
    if return_meta:
        return ink_u8, sup_mask, meta
    return ink_u8, sup_mask


def load_dual_reader_consensus_2d(
    primary_url: str | Path,
    secondary_url: str | Path | None = None,
    *,
    low_thr: float = 0.28,
    high_thr: float = 0.62,
    max_disagreement: float = 0.22,
    timeout: int = 120,
    return_disagreement: bool = False,
    strict_shape: bool = True,
) -> tuple[Any, ...]:
    """Load 2D dual-reader ink maps and build agreement mask (+ optional raw disagreement map `|p1-p2|`).

    Fail-closed on shape mismatch when `strict_shape=True` (prevents silent fallback to an
    unmasked single reader!). When `return_disagreement=True`, returns `(avg_u8, agree_bool, diff_u8)`.
    """
    p1 = load_ink_map_2d(primary_url, timeout=timeout)
    if not secondary_url:
        if return_disagreement:
            return p1, None, None
        return p1, None
    p2 = load_ink_map_2d(secondary_url, timeout=timeout)
    if p1.shape != p2.shape:
        if strict_shape:
            raise ValueError(
                f"Dual-reader shape mismatch (fail-closed): primary={p1.shape} vs secondary={p2.shape} "
                f"({primary_url} vs {secondary_url})"
            )
        if return_disagreement:
            return p1, None, None
        return p1, None

    if p1.dtype == np.uint8 and p2.dtype == np.uint8:
        lo_u8 = int(round(low_thr * 255.0))
        hi_u8 = int(round(high_thr * 255.0))
        diff_u8 = int(round(max_disagreement * 255.0))
        avg = ((p1.astype(np.uint16) + p2.astype(np.uint16)) >> 1).astype(np.uint8)
        diff = np.abs(p1.astype(np.int16) - p2.astype(np.int16)).astype(np.uint8)
        agree = ((p1 >= hi_u8) & (p2 >= hi_u8)) | ((p1 <= lo_u8) & (p2 <= lo_u8)) | (diff <= diff_u8)
        if return_disagreement:
            return avg, agree, diff
        return avg, agree

    p1_f = (p1.astype(np.float32) / 255.0) if p1.dtype == np.uint8 else p1.astype(np.float32)
    p2_f = (p2.astype(np.float32) / 255.0) if p2.dtype == np.uint8 else p2.astype(np.float32)
    avg_f = 0.5 * (p1_f + p2_f)
    diff_f = np.abs(p1_f - p2_f)
    agree = ((p1_f >= high_thr) & (p2_f >= high_thr)) | ((p1_f <= low_thr) & (p2_f <= low_thr)) | (diff_f <= max_disagreement)
    avg_u8 = np.rint(np.clip(avg_f, 0.0, 1.0) * 255.0).astype(np.uint8)
    if return_disagreement:
        diff_out = np.rint(np.clip(diff_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        return avg_u8, agree, diff_out
    return avg_u8, agree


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


def sanitize_offsheet_guard(
    candidate_guard: np.ndarray,
    protected_surfaces: np.ndarray,
    *,
    dilate_iters: int = 1,
) -> tuple[np.ndarray, dict[str, int]]:
    """Remove any off-sheet negative guard voxel overlapping or adjacent to any known papyrus surface.

    Prevents contradictory supervision where Sheet A's off-sheet negative guard labels neighboring
    Sheet B's real ink as 0 on tightly wrapped scroll layers.
    """
    cand = candidate_guard > 0
    prot = protected_surfaces > 0
    if dilate_iters > 0 and np.any(prot):
        from scipy.ndimage import binary_dilation

        prot = binary_dilation(prot, iterations=int(dilate_iters))
    conflict = cand & prot
    safe = cand & (~prot)
    stats = {
        "candidate_guard_voxels": int(cand.sum()),
        "conflict_rejected_voxels": int(conflict.sum()),
        "safe_guard_voxels": int(safe.sum()),
    }
    return safe.astype(np.float32), stats


@dataclass
class ProjectedCropTargets:
    ink_target: np.ndarray  # (D, H, W) float32 in [0, 1]
    ink_mask: np.ndarray  # (D, H, W) float32 binary on-sheet validity (1.0) + optional guard tag
    surface_target: np.ndarray  # (D, H, W) float32 in [0, 1]
    offsheet_neg_mask: np.ndarray  # (D, H, W) float32 neighbor-safe anti-bleeding mask
    supervised_voxels: int
    positive_ink_voxels: int
    ink_loss_weight: np.ndarray | None = None  # (D, H, W) float32 normal-distance Gaussian weight in [0, 1]
    uv_samples: dict[str, np.ndarray] | None = None  # Floating-point supervised UV samples for direct recto loss
    reader_disagreement: np.ndarray | None = None  # (D, H, W) float32 in [0, 1] for dual-reader confidence


def project_2d_ink_to_3d_crop(
    surface: TifXYZSurface,
    ink_2d: np.ndarray,
    crop_origin_zyx: tuple[int, int, int],
    crop_shape_zyx: tuple[int, int, int],
    *,
    supervision_mask_2d: np.ndarray | None = None,
    disagreement_2d: np.ndarray | None = None,
    uv_mapping: UVGridMapping | None = None,
    protected_surface_mask: np.ndarray | None = None,
    guard_dilate_iters: int = 1,
    ink_slab_half_voxels: float = 1.0,
    normal_sigma: float = 0.85,
    surface_slab_half_voxels: float = 1.0,
    offsheet_guard_range: tuple[float, float] = (3.0, 5.5),
    offsheet_guard_weight: float = 0.35,
    ink_positive_threshold: float = 0.5,
    sample_stride_uv: int | None = None,
    max_uv_samples: int = 0,
    uv_bce_samples: int = 0,
    uv_rank_samples: int = 0,
    uv_border_margin: float | None = None,
    uv_tile_size: int = 64,
    sample_rng: np.random.Generator | None = None,
) -> ProjectedCropTargets:
    """Splat a 2D ink map aligned to `surface` into a single 3D crop `[z0:z1, y0:y1, x0:x1]`.

    Fixes all verified projection defects:
    - Preserves original UV affine via `UVGridMapping` (zero downsampling coordinate drift).
    - Separates `ink_target`, binary on-sheet `ink_mask`, and peak Gaussian `ink_loss_weight` so
      normal-distance concentration is NOT canceled by division on homogeneous ink!
    - Generates candidate off-sheet guards strictly from supervised surface points when
      `supervision_mask_2d` is present and clears all voxels within `guard_dilate_iters` of
      `protected_surface_mask | surface_target | on_sheet` so neighboring sheets' ink is NEVER
      trained as negative 0!
    - Optionally returns `uv_samples` (floating-point crop-local `zyx`, `normals_zyx`, `target`,
      `tile_id`) for differentiable direct-recto supervision (`grid_sample`) in Round 8.
    """
    z0, y0, x0 = crop_origin_zyx
    D, H, W = crop_shape_zyx
    z1, y1, x1 = z0 + D, y0 + H, x0 + W
    pad = max(ink_slab_half_voxels, offsheet_guard_range[1]) + 3.0

    near = (
        surface.valid
        & (surface.z >= z0 - pad) & (surface.z <= z1 + pad)
        & (surface.y >= y0 - pad) & (surface.y <= y1 + pad)
        & (surface.x >= x0 - pad) & (surface.x <= x1 + pad)
    )

    ink_sum = np.zeros((D, H, W), dtype=np.float32)
    ink_cnt = np.zeros((D, H, W), dtype=np.float32)
    ink_w_max = np.zeros((D, H, W), dtype=np.float32)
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
            ink_loss_weight=ink_w_max,
            uv_samples=None,
        )

    gy_idx, gx_idx = np.nonzero(near)
    gy_min, gy_max = max(0, int(gy_idx.min()) - 1), min(surface.x.shape[0] - 1, int(gy_idx.max()) + 1)
    gx_min, gx_max = max(0, int(gx_idx.min()) - 1), min(surface.x.shape[1] - 1, int(gx_idx.max()) + 1)

    H_ink, W_ink = ink_2d.shape
    mapping = uv_mapping or UVGridMapping.from_surface_and_shape(surface, H_ink, W_ink, downsample=1)
    v_start, v_end, u_start, u_end = mapping.grid_to_uv_bounds(gy_min, gy_max, gx_min, gx_max, H_ink, W_ink)

    if sample_stride_uv is None:
        ratio = surface.scale_y / max(mapping.eff_sy, 1e-6)
        stride_uv = max(1, int(round(ratio / 2.0)))
    else:
        stride_uv = max(1, int(sample_stride_uv))

    vs = np.arange(v_start, v_end, stride_uv, dtype=np.int32)
    us = np.arange(u_start, u_end, stride_uv, dtype=np.int32)
    if vs.size == 0 or us.size == 0:
        return ProjectedCropTargets(ink_sum, ink_cnt, surf_mask, offsheet_mask, 0, 0, ink_loss_weight=ink_w_max)

    vv, uu = np.meshgrid(vs, us, indexing="ij")
    gy, gx = mapping.uv_to_grid(vv, uu)

    px, ok_x = _bilinear_sample_masked(surface.x, surface.valid, gy, gx)
    py, ok_y = _bilinear_sample_masked(surface.y, surface.valid, gy, gx)
    pz, ok_z = _bilinear_sample_masked(surface.z, surface.valid, gy, gx)
    ok = ok_x & ok_y & ok_z

    if not np.any(ok):
        return ProjectedCropTargets(ink_sum, ink_cnt, surf_mask, offsheet_mask, 0, 0, ink_loss_weight=ink_w_max)

    nx_g, ny_g, nz_g = compute_grid_normals(surface)
    valid_n = surface.valid & ((nx_g * nx_g + ny_g * ny_g + nz_g * nz_g) > 0.25)
    nx, ok_nx = _bilinear_sample_masked(nx_g, valid_n, gy, gx)
    ny, ok_ny = _bilinear_sample_masked(ny_g, valid_n, gy, gx)
    nz, ok_nz = _bilinear_sample_masked(nz_g, valid_n, gy, gx)
    n_len_raw = np.sqrt(nx * nx + ny * ny + nz * nz)
    ok_n = ok_nx & ok_ny & ok_nz & (n_len_raw > 1e-4)
    n_len = np.where(ok_n, n_len_raw, 1.0)
    nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

    in_crop = (
        ok
        & ok_n
        & (pz >= z0 - pad) & (pz < z1 + pad)
        & (py >= y0 - pad) & (py < y1 + pad)
        & (px >= x0 - pad) & (px < x1 + pad)
    )
    if not np.any(in_crop):
        return ProjectedCropTargets(ink_sum, ink_cnt, surf_mask, offsheet_mask, 0, 0, ink_loss_weight=ink_w_max)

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

    if disagreement_2d is not None:
        dis_raw = disagreement_2d[vv_f, uu_f]
        dis_f = (dis_raw.astype(np.float32) / 255.0) if dis_raw.dtype == np.uint8 else dis_raw.astype(np.float32, copy=False)
    else:
        dis_f = None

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
        weight_max_arr: np.ndarray | None = None,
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
            zi = np.rint(pz_p + off * nz_p).astype(np.int32)
            yi = np.rint(py_p + off * ny_p).astype(np.int32)
            xi = np.rint(px_p + off * nx_p).astype(np.int32)
            inside = (zi >= 0) & (zi < D) & (yi >= 0) & (yi < H) & (xi >= 0) & (xi < W)
            if not np.any(inside):
                continue
            zi_i, yi_i, xi_i = zi[inside], yi[inside], xi[inside]
            if offset_weights is not None:
                # Exact translation-invariant normal distance from voxel center to surface point
                d_norm = (
                    (zi_i.astype(np.float32) - pz_p[inside]) * nz_p[inside]
                    + (yi_i.astype(np.float32) - py_p[inside]) * ny_p[inside]
                    + (xi_i.astype(np.float32) - px_p[inside]) * nx_p[inside]
                )
                w_pt = np.exp(-0.5 * (d_norm / sigma_n) ** 2).astype(np.float32)
            else:
                w_pt = 1.0
            if vals_p is not None:
                np.add.at(target_arr, (zi_i, yi_i, xi_i), vals_p[inside] * w_pt)
            else:
                target_arr[zi_i, yi_i, xi_i] = 1.0
            if count_arr is not None:
                np.add.at(count_arr, (zi_i, yi_i, xi_i), w_pt)
            if weight_max_arr is not None:
                np.maximum.at(weight_max_arr, (zi_i, yi_i, xi_i), w_pt)

    # 1. Center-inclusive weighted ink slab along surface normal, preserving peak Gaussian
    #    weight separately in `ink_w_max` (so it is NOT canceled by division on uniform ink!)
    n_ink_half = max(1, int(round(ink_slab_half_voxels / 0.5))) if ink_slab_half_voxels > 0 else 0
    ink_offsets = (
        np.linspace(-ink_slab_half_voxels, ink_slab_half_voxels, num=2 * n_ink_half + 1)
        if n_ink_half > 0
        else np.array([0.0], dtype=np.float32)
    )
    sigma_n = max(float(normal_sigma), 0.35)
    ink_weights = np.exp(-0.5 * (ink_offsets / sigma_n) ** 2).astype(np.float32)
    _splat_offsets(
        ink_offsets,
        ink_f,
        ink_sum,
        ink_cnt,
        point_mask=sup_f,
        offset_weights=ink_weights,
        weight_max_arr=ink_w_max,
    )
    dis_vol: np.ndarray | None = None
    if dis_f is not None:
        dis_sum = np.zeros((D, H, W), dtype=np.float32)
        _splat_offsets(
            ink_offsets,
            dis_f,
            dis_sum,
            None,
            point_mask=sup_f,
            offset_weights=ink_weights,
            weight_max_arr=None,
        )
        dis_vol = np.zeros((D, H, W), dtype=np.float32)
        on_tmp = ink_cnt > 0
        dis_vol[on_tmp] = np.clip(dis_sum[on_tmp] / ink_cnt[on_tmp], 0.0, 1.0)

    # 2. Tight center-inclusive recto surface slab (projected from ALL valid mesh points)
    n_surf_half = max(1, int(round(surface_slab_half_voxels / 0.5))) if surface_slab_half_voxels > 0 else 0
    surf_offsets = (
        np.linspace(-surface_slab_half_voxels, surface_slab_half_voxels, num=2 * n_surf_half + 1)
        if n_surf_half > 0
        else np.array([0.0], dtype=np.float32)
    )
    _splat_offsets(surf_offsets, None, surf_mask, None)

    # 3. Off-sheet anti-bleeding negative guard: strictly generated from supervised surface points
    #    (never from completely unannotated papyrus!) and sanitized against all protected surfaces!
    if offsheet_guard_range[1] > offsheet_guard_range[0]:
        pos_offs = np.linspace(offsheet_guard_range[0], offsheet_guard_range[1], num=4)
        guard_offs = np.concatenate([-pos_offs, pos_offs])
        _splat_offsets(guard_offs, None, offsheet_mask, None, point_mask=sup_f)

    on_sheet = ink_cnt > 0
    ink_target = np.zeros_like(ink_sum)
    ink_target[on_sheet] = ink_sum[on_sheet] / ink_cnt[on_sheet]

    # Protect target sheet + ink + any known neighbor/M7 surfaces before finalizing guard!
    protected = on_sheet | (surf_mask > 0)
    if protected_surface_mask is not None:
        protected = protected | (protected_surface_mask > 0)
    offsheet_final, _ = sanitize_offsheet_guard(offsheet_mask, protected, dilate_iters=guard_dilate_iters)
    # Also ensure strictly disjoint from on_sheet even if dilate_iters == 0
    offsheet_final[on_sheet] = 0.0

    ink_mask = np.zeros_like(ink_sum)
    ink_mask[on_sheet] = 1.0
    ink_mask[offsheet_final > 0] = float(offsheet_guard_weight)

    supervised_voxels = int(on_sheet.sum())
    positive_ink_voxels = int(((ink_target >= ink_positive_threshold) & on_sheet).sum())

    # Optional floating-point supervised UV samples for direct differentiable recto supervision
    uv_samples: dict[str, np.ndarray] | None = None
    split_uv_mode = (uv_bce_samples > 0) or (uv_rank_samples > 0)
    if split_uv_mode or max_uv_samples > 0:
        default_margin = 5.0 if split_uv_mode else max(ink_slab_half_voxels, 2.0)
        margin_in = float(uv_border_margin) if uv_border_margin is not None else default_margin
        strict_in = (
            (pz_f >= margin_in) & (pz_f < D - margin_in)
            & (py_f >= margin_in) & (py_f < H - margin_in)
            & (px_f >= margin_in) & (px_f < W - margin_in)
        )
        if sup_f is not None:
            strict_in = strict_in & sup_f
        cand_idxs = np.flatnonzero(strict_in)
        if cand_idxs.size > 0:
            rng_s = sample_rng or np.random.default_rng(0)
            ts = max(1, int(uv_tile_size))

            def _pack_uv(sel: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
                v_orig_s = vv_f[sel] * mapping.downsample
                u_orig_s = uu_f[sel] * mapping.downsample
                tv = (v_orig_s // ts).astype(np.int32)
                tu = (u_orig_s // ts).astype(np.int32)
                tile_id = (tv * 65536 + tu).astype(np.int32)
                d_out: dict[str, np.ndarray] = {
                    f"{prefix}zyx": np.stack([pz_f[sel], py_f[sel], px_f[sel]], axis=-1).astype(np.float32),
                    f"{prefix}normals_zyx": np.stack([nz_f[sel], ny_f[sel], nx_f[sel]], axis=-1).astype(np.float32),
                    f"{prefix}ink_target": ink_f[sel].astype(np.float32),
                    f"{prefix}tile_id": tile_id,
                }
                if dis_f is not None:
                    d_out[f"{prefix}disagree"] = dis_f[sel].astype(np.float32)
                return d_out

            def _stratified_select(cands: np.ndarray, max_n: int) -> np.ndarray:
                if cands.size <= max_n:
                    return cands
                pos_c = cands[ink_f[cands] >= ink_positive_threshold]
                neg_c = cands[ink_f[cands] < ink_positive_threshold]
                if pos_c.size > 0 and neg_c.size > 0:
                    n_pos = min(pos_c.size, max_n // 2)
                    n_neg = min(neg_c.size, max_n - n_pos)
                    rem = max_n - n_pos - n_neg
                    if rem > 0:
                        if pos_c.size - n_pos >= rem:
                            n_pos += rem
                        elif neg_c.size - n_neg >= rem:
                            n_neg += rem
                    return np.concatenate([
                        rng_s.choice(pos_c, size=n_pos, replace=False),
                        rng_s.choice(neg_c, size=n_neg, replace=False),
                    ])
                return rng_s.choice(cands, size=max_n, replace=False)

            uv_samples = {}
            if split_uv_mode:
                uv_samples["uv_nat_pos_rate"] = np.float32((ink_f[cand_idxs] >= ink_positive_threshold).mean())
                if uv_bce_samples > 0:
                    # Natural-distribution uniform random sample (zero prior shift!)
                    sel_bce = cand_idxs if cand_idxs.size <= uv_bce_samples else rng_s.choice(cand_idxs, size=uv_bce_samples, replace=False)
                    uv_samples.update(_pack_uv(sel_bce, "uv_bce_"))
                if uv_rank_samples > 0:
                    # Stratified sample strictly for within-tile ranking & normal depth margin
                    sel_rk = _stratified_select(cand_idxs, uv_rank_samples)
                    uv_samples.update(_pack_uv(sel_rk, "uv_rank_"))
            else:
                sel = _stratified_select(cand_idxs, max_uv_samples)
                uv_samples.update(_pack_uv(sel, "uv_"))

    return ProjectedCropTargets(
        ink_target=ink_target,
        ink_mask=ink_mask,
        surface_target=surf_mask,
        offsheet_neg_mask=offsheet_final,
        supervised_voxels=supervised_voxels,
        positive_ink_voxels=positive_ink_voxels,
        ink_loss_weight=ink_w_max,
        uv_samples=uv_samples,
        reader_disagreement=dis_vol,
    )
