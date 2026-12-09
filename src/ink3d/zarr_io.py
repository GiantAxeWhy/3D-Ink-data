"""Cloud-native OME-Zarr streaming I/O and strictly crop-local normalization."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def _ensure_ca_bundle() -> None:
    """Ensure aiohttp/botocore find certifi's CA bundle on macOS framework Python builds."""
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except Exception:
            pass


def normalize_crop_percentile(
    crop: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.5,
    eps: float = 1e-6,
) -> np.ndarray:
    """Normalize a single 3D CT crop strictly using its own voxel statistics.

    Satisfies the 3D Ink Detection Prize rule that inference may not depend on any
    information outside the current <= 2.5 mm crop.
    """
    arr = np.asarray(crop, dtype=np.float32)
    nonzero = arr[arr > 0]
    sample = nonzero if nonzero.size >= 64 else arr.ravel()
    lo, hi = np.percentile(sample, [p_low, p_high])
    if hi - lo < eps:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - float(lo)) / float(hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def open_ome_zarr_array(uri: str | Path, level: int = 0, max_retries: int = 5) -> Any:
    """Open an OME-Zarr pyramid level from local path, s3://, or https:// URL (Zarr v2 & v3 compatible)."""
    _ensure_ca_bundle()
    import fsspec
    import zarr

    uri_str = str(uri).rstrip("/")
    zarr_major = int(zarr.__version__.split(".")[0])

    last_exc: Exception | None = None
    for attempt in range(max(1, max_retries)):
        try:
            if uri_str.startswith(("s3://", "http://", "https://")):
                if zarr_major >= 3 and hasattr(zarr.storage, "FsspecStore"):
                    if uri_str.startswith("s3://"):
                        storage_options = {"anon": True}
                    else:
                        # Honor HTTP_PROXY / HTTPS_PROXY env vars inside aiohttp
                        storage_options = {"client_kwargs": {"trust_env": True}}
                    store = zarr.storage.FsspecStore.from_url(uri_str, storage_options=storage_options)
                else:
                    if uri_str.startswith("s3://"):
                        fs = fsspec.filesystem("s3", anon=True)
                    else:
                        fs = fsspec.filesystem("https", client_kwargs={"trust_env": True})
                    store = fs.get_mapper(uri_str)
            else:
                store = uri_str

            root = zarr.open(store, mode="r")
            if isinstance(root, zarr.Array):
                return root
            level_key = str(level)
            if level_key in root:
                return root[level_key]
            raise KeyError(f"OME-Zarr level {level_key!r} not found in {uri_str}; keys={list(root.array_keys())}")
        except KeyError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max(1, max_retries):
                break
            time.sleep(min(2.0 * (2 ** attempt), 15.0))
    assert last_exc is not None
    raise last_exc


def read_subvolume_padded(
    arr: Any,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    fill_value: int | float = 0,
    max_retries: int = 4,
) -> np.ndarray:
    """Read a 3D subvolume `[z0:z1, y0:y1, x0:x1]` with zero-padding near volume borders."""
    Z, Y, X = arr.shape[:3]
    out_shape = (z1 - z0, y1 - y0, x1 - x0)
    out = np.full(out_shape, fill_value, dtype=arr.dtype)

    sz0, sz1 = max(0, z0), min(Z, z1)
    sy0, sy1 = max(0, y0), min(Y, y1)
    sx0, sx1 = max(0, x0), min(X, x1)

    if sz0 < sz1 and sy0 < sy1 and sx0 < sx1:
        dz0, dy0, dx0 = sz0 - z0, sy0 - y0, sx0 - x0
        sub = None
        last_exc: Exception | None = None
        for attempt in range(max(1, max_retries)):
            try:
                sub = np.asarray(arr[sz0:sz1, sy0:sy1, sx0:sx1])
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= max(1, max_retries):
                    raise
                time.sleep(min(1.5 * (2 ** attempt), 10.0))
        assert sub is not None
        out[
            dz0 : dz0 + (sz1 - sz0),
            dy0 : dy0 + (sy1 - sy0),
            dx0 : dx0 + (sx1 - sx0),
        ] = sub
    return out


def create_output_ome_zarr(
    out_path: str | Path,
    shape_zyx: tuple[int, int, int],
    chunks_zyx: tuple[int, int, int] = (128, 128, 128),
    dtype: str = "uint8",
    pixel_size_um: float | None = None,
    extra_attrs: dict[str, Any] | None = None,
) -> Any:
    """Create a local OME-Zarr v0.4 volume for 3D ink predictions (level 0, Zarr v2 & v3 compatible)."""
    import zarr

    out_path = Path(out_path)
    root = zarr.open_group(str(out_path), mode="w")
    eff_chunks = tuple(min(c, s) for c, s in zip(chunks_zyx, shape_zyx))
    if hasattr(root, "create_array"):
        arr = root.create_array(
            "0",
            shape=shape_zyx,
            chunks=eff_chunks,
            dtype=dtype,
            overwrite=True,
        )
    else:
        arr = root.create_dataset(
            "0",
            shape=shape_zyx,
            chunks=eff_chunks,
            dtype=dtype,
            overwrite=True,
        )
    scale = [pixel_size_um, pixel_size_um, pixel_size_um] if pixel_size_um else [1.0, 1.0, 1.0]
    root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": "3d_ink_prediction",
            "axes": [
                {"name": "z", "type": "space", "unit": "micrometer"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [{"type": "scale", "scale": scale}],
                }
            ],
        }
    ]
    if extra_attrs:
        for k, v in extra_attrs.items():
            root.attrs[k] = v
    return arr
