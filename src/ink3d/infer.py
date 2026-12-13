"""Whole-volume and z-ROI 3D ink inference CLI (`ink3d-infer`).

Strictly satisfies all 3D Ink Detection Prize inference rules:
- Input crop is verified <= 2.5 mm on every axis before inference starts.
- Normalization and model forward pass use ONLY voxels inside the current crop.
- No segmentation, mesh, or global volume statistics are used.
- Overlapping adjacent crops are combined exclusively via 3D Gaussian-weighted tiling
  (explicitly permitted: "simple blending of overlapping predictions from adjacent crops").
- Supports running on an entire scroll volume OR any requested z-range (`--z-range Z0 Z1`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from tqdm import tqdm

from ink3d.compliance import validate_crop_physical_size
from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.models.dinovol_unet3d import DinovolInkConfig, DinovolInkUNet3D
from ink3d.models.resunet3d import InkSurfaceResUNet3D, ModelConfig
from ink3d.zarr_io import (
    create_output_ome_zarr,
    normalize_crop_percentile,
    open_ome_zarr_array,
    read_subvolume_padded,
)


def make_gaussian_weight_3d(crop_size: int, sigma_scale: float = 0.25) -> np.ndarray:
    """Create a smooth 3D separable Gaussian blending window strictly > 0."""
    coords = np.linspace(-1.0, 1.0, crop_size, dtype=np.float32)
    g1d = np.exp(-0.5 * (coords / sigma_scale) ** 2)
    g1d = np.maximum(g1d, 1e-3)
    w = g1d[:, None, None] * g1d[None, :, None] * g1d[None, None, :]
    return w.astype(np.float32)


def tile_starts(length: int, crop_size: int, stride: int) -> list[int]:
    if length <= crop_size:
        return [0]
    starts = list(range(0, length - crop_size + 1, stride))
    if starts[-1] != length - crop_size:
        starts.append(length - crop_size)
    return starts


def resolve_roi_tile_starts(
    vol_len: int,
    roi_start: int,
    roi_end: int,
    crop_size: int,
    stride: int,
    *,
    tile_mode: str = "legacy",
    lattice_offset: int = 0,
) -> list[int]:
    """Return global-volume tile start coordinates covering `[roi_start, roi_end)`.

    Modes:
    - `legacy`: ROI-relative tiling (`roi_start + tile_starts(roi_len, ...)`), matching R1-R7.
    - `centered`: Centers thin axes (`roi_len < crop_size`, e.g. PHerc0814 Y=137) symmetrically
      around the ROI midpoint instead of asymmetrically placing all extra context on +axis.
    - `global_lattice`: Anchors tiles on a whole-volume grid `lattice_offset + k * stride`,
      guaranteeing exact physical agreement between ROI inference and whole-scroll inference.
    """
    roi_len = roi_end - roi_start
    max_start = max(0, vol_len - crop_size)
    if tile_mode == "legacy":
        return [roi_start + s for s in tile_starts(roi_len, crop_size, stride)]
    if tile_mode == "centered":
        if roi_len < crop_size:
            mid = (roi_start + roi_end) // 2
            s0 = int(np.clip(mid - crop_size // 2, 0, max_start))
            return [s0]
        return [roi_start + s for s in tile_starts(roi_len, crop_size, stride)]
    if tile_mode == "global_lattice":
        off = int(lattice_offset) % max(1, stride)
        if vol_len <= crop_size:
            return [0]
        all_starts = list(range(off, max_start + 1, stride))
        if not all_starts or all_starts[0] > 0:
            all_starts.insert(0, 0)
        if all_starts[-1] != max_start:
            all_starts.append(max_start)
        active = [s for s in all_starts if (s + crop_size) > roi_start and s < roi_end]
        return active if active else [int(np.clip(roi_start, 0, max_start))]
    raise ValueError(f"Unsupported tile_mode={tile_mode!r}; expected 'legacy', 'centered', or 'global_lattice'")


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    use_ema: bool = True,
    crop_size_override: int | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arch = str(ckpt.get("arch", "resunet3d")).strip().lower()
    if arch == "dinovol":
        cfg = DinovolInkConfig.from_dict(ckpt["model_config"])
        cfg.grad_checkpoint = False
        if crop_size_override is not None:
            cfg.crop_size = (int(crop_size_override), int(crop_size_override), int(crop_size_override))
        model: torch.nn.Module = DinovolInkUNet3D(cfg)
    else:
        cfg_res = ModelConfig.from_dict(ckpt["model_config"])
        cfg_res.grad_checkpoint = False
        model = InkSurfaceResUNet3D(cfg_res)
    state = ckpt["ema_model"] if (use_ema and "ema_model" in ckpt) else ckpt["model"]
    model.load_state_dict(state)
    model.to(device).eval()
    return model, ckpt


_TTA_FLIP_SETS: dict[int, list[tuple[int, ...]]] = {
    1: [()],
    4: [(), (2,), (3,), (4,)],
    8: [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)],
}


@torch.no_grad()
def predict_single_crop(
    model: torch.nn.Module,
    ct_crop: np.ndarray,
    device: torch.device,
    *,
    normalization_scheme: str = "percentile",
    amp_enabled: bool = True,
    tta_flips: bool = False,
    tta_mode: int | None = None,
    surface_gate_alpha: float = 0.0,
) -> np.ndarray:
    """Predict 3D ink probability for one <= 2.5 mm CT crop using ONLY voxels in that crop."""
    if normalization_scheme == "percentile":
        norm_crop = normalize_crop_percentile(ct_crop)
    else:
        norm_crop = normalize_crop_for_dinovol(ct_crop, scheme=normalization_scheme)
    x = torch.from_numpy(norm_crop).unsqueeze(0).unsqueeze(0).to(device)
    native_bf16 = (
        amp_enabled
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    eff_tta = int(tta_mode) if tta_mode is not None else (4 if tta_flips else 1)
    if eff_tta not in _TTA_FLIP_SETS:
        raise ValueError(f"tta_mode must be one of {sorted(_TTA_FLIP_SETS)}, got {eff_tta}")
    flip_sets = _TTA_FLIP_SETS[eff_tta]

    acc = None
    for dims in flip_sets:
        xi = torch.flip(x, dims=dims) if dims else x
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_enabled and device.type == "cuda")):
            out = model(xi)
            prob = torch.sigmoid(out["ink_logits"])
            if surface_gate_alpha > 0.0 and "surface_logits" in out:
                # Crop-local auxiliary recto surface gating (allowed: predicted from same crop)
                surf_prob = torch.sigmoid(out["surface_logits"])
                prob = prob * ((1.0 - surface_gate_alpha) + surface_gate_alpha * surf_prob)
        if dims:
            prob = torch.flip(prob, dims=dims)
        prob_f32 = prob.float()
        acc = prob_f32 if acc is None else (acc + prob_f32)

    mean_prob = (acc / float(len(flip_sets))).squeeze(0).squeeze(0).cpu().numpy()
    return np.clip(mean_prob, 0.0, 1.0).astype(np.float32)


@torch.inference_mode()
def predict_single_crop_ensemble(
    models_and_norms: Sequence[tuple[torch.nn.Module, str]],
    ct_crop: np.ndarray,
    device: torch.device,
    *,
    weights: Sequence[float] | None = None,
    amp_enabled: bool = True,
    tta_flips: bool = False,
    tta_mode: int | None = None,
    surface_gate_alpha: float = 0.0,
    surface_gate_member_index: int | None = None,
) -> np.ndarray:
    """Predict fixed-weight multi-backbone 3D ink probability strictly inside one <= 2.5 mm crop.

    When `surface_gate_member_index` is specified (e.g. using R7's surface head to gate R5+R6),
    the shared surface probability is computed from the SAME crop and SAME TTA orientation and
    applied inside every TTA view before averaging (100% crop-local).
    """
    if not models_and_norms:
        raise ValueError("models_and_norms must be non-empty")
    if weights is None:
        w = [1.0 / len(models_and_norms)] * len(models_and_norms)
    else:
        if len(weights) != len(models_and_norms):
            raise ValueError(f"weights length ({len(weights)}) != models length ({len(models_and_norms)})")
        if any(v < 0.0 for v in weights) or sum(weights) <= 0.0:
            raise ValueError(f"Ensemble weights must be non-negative with positive sum, got {weights}")
        if surface_gate_member_index is None and any(v <= 0.0 for v in weights):
            raise ValueError(f"All ensemble weights must be > 0, got {weights}")
        tot = float(sum(weights))
        w = [float(v) / tot for v in weights]

    if surface_gate_member_index is None:
        blended: np.ndarray | None = None
        for (model, norm_scheme), wi in zip(models_and_norms, w):
            pred = predict_single_crop(
                model,
                ct_crop,
                device=device,
                normalization_scheme=norm_scheme,
                amp_enabled=amp_enabled,
                tta_flips=tta_flips,
                tta_mode=tta_mode,
                surface_gate_alpha=surface_gate_alpha,
            )
            blended = (pred * wi) if blended is None else (blended + pred * wi)
        assert blended is not None
        return np.clip(blended, 0.0, 1.0).astype(np.float32)

    if not (0 <= surface_gate_member_index < len(models_and_norms)):
        raise ValueError(f"Invalid surface_gate_member_index={surface_gate_member_index}")

    eff_tta = int(tta_mode) if tta_mode is not None else (4 if tta_flips else 1)
    if eff_tta not in _TTA_FLIP_SETS:
        raise ValueError(f"tta_mode must be one of {sorted(_TTA_FLIP_SETS)}, got {eff_tta}")
    flip_sets = _TTA_FLIP_SETS[eff_tta]

    native_bf16 = (
        amp_enabled
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_autocast = amp_enabled and device.type == "cuda"

    # Reuse crop-local normalized tensors by scheme
    norm_cache: dict[str, torch.Tensor] = {}
    for _, scheme in models_and_norms:
        if scheme not in norm_cache:
            arr = normalize_crop_percentile(ct_crop) if scheme == "percentile" else normalize_crop_for_dinovol(ct_crop, scheme=scheme)
            norm_cache[scheme] = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)

    acc: torch.Tensor | None = None
    gate_model, gate_scheme = models_and_norms[surface_gate_member_index]
    for dims in flip_sets:
        xg = norm_cache[gate_scheme]
        xgi = torch.flip(xg, dims=dims) if dims else xg
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
            g_out = gate_model(xgi)
        gate_surf = torch.sigmoid(g_out["surface_logits"]).float() if "surface_logits" in g_out else None
        gate_factor = ((1.0 - surface_gate_alpha) + surface_gate_alpha * gate_surf) if (surface_gate_alpha > 0.0 and gate_surf is not None) else None

        view_blend: torch.Tensor | None = None
        for idx, ((model, scheme), wi) in enumerate(zip(models_and_norms, w)):
            if wi <= 0.0:
                continue
            if idx == surface_gate_member_index:
                ink_p = torch.sigmoid(g_out["ink_logits"]).float()
            else:
                xm = norm_cache[scheme]
                xmi = torch.flip(xm, dims=dims) if dims else xm
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                    m_out = model(xmi)
                ink_p = torch.sigmoid(m_out["ink_logits"]).float()
            if gate_factor is not None:
                ink_p = ink_p * gate_factor
            term = ink_p * float(wi)
            view_blend = term if view_blend is None else (view_blend + term)

        assert view_blend is not None
        if dims:
            view_blend = torch.flip(view_blend, dims=dims)
        acc = view_blend if acc is None else (acc + view_blend)

    assert acc is not None
    mean_prob = (acc / float(len(flip_sets))).squeeze(0).squeeze(0).cpu().numpy()
    return np.clip(mean_prob, 0.0, 1.0).astype(np.float32)


def run_volume_inference(
    input_zarr: str | Path,
    checkpoint_path: Path | Sequence[Path],
    output_zarr: str | Path,
    *,
    ensemble_weights: Sequence[float] | None = None,
    pixel_size_um: float = 9.362,
    crop_size: int | None = None,
    overlap: float = 0.25,
    z_range: tuple[int, int] | None = None,
    y_range: tuple[int, int] | None = None,
    x_range: tuple[int, int] | None = None,
    level: int = 0,
    tta_flips: bool = False,
    tta_mode: int | None = None,
    surface_gate_alpha: float = 0.0,
    surface_gate_member_index: int | None = None,
    tile_mode: str = "legacy",
    lattice_offset: int = 0,
    min_nonzero_fraction: float = 0.005,
    xy_block_size: int = 1024,
    use_ema: bool = True,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Run tiled 3D ink inference over a whole OME-Zarr volume or a specified z-ROI."""
    if not (0.0 <= overlap < 0.75):
        raise ValueError(f"overlap must be in [0.0, 0.75), got {overlap}")

    ckpt_paths = (
        [Path(checkpoint_path)]
        if isinstance(checkpoint_path, (str, Path))
        else [Path(p) for p in checkpoint_path]
    )
    if not ckpt_paths:
        raise ValueError("At least one checkpoint path is required")
    if ensemble_weights is not None:
        if len(ensemble_weights) != len(ckpt_paths):
            raise ValueError(
                f"ensemble_weights length ({len(ensemble_weights)}) != checkpoints length ({len(ckpt_paths)})"
            )
        if any(float(v) < 0.0 for v in ensemble_weights) or sum(float(v) for v in ensemble_weights) <= 0.0:
            raise ValueError(f"ensemble_weights must be non-negative with positive sum, got {ensemble_weights}")
        if surface_gate_member_index is None and any(float(v) <= 0.0 for v in ensemble_weights):
            raise ValueError(f"All ensemble_weights must be > 0, got {ensemble_weights}")
        w_sum = float(sum(float(v) for v in ensemble_weights))
        norm_weights = [float(v) / w_sum for v in ensemble_weights]
    else:
        norm_weights = [1.0 / len(ckpt_paths)] * len(ckpt_paths)

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    models_and_norms: list[tuple[torch.nn.Module, str]] = []
    first_ckpt: dict[str, Any] = {}
    for idx, cp in enumerate(ckpt_paths):
        m, ck = load_model_from_checkpoint(
            cp,
            device=device,
            use_ema=use_ema,
            crop_size_override=crop_size,
        )
        if idx == 0:
            first_ckpt = ck
        models_and_norms.append((m, str(ck.get("normalization_scheme", "percentile"))))

    eff_tta = int(tta_mode) if tta_mode is not None else (4 if tta_flips else 1)

    eff_crop = int(crop_size or first_ckpt.get("crop_size", 128))
    phys = validate_crop_physical_size((eff_crop, eff_crop, eff_crop), pixel_size_um)
    stride = max(1, int(round(eff_crop * (1.0 - overlap))))

    vol = open_ome_zarr_array(input_zarr, level=level)
    Z, Y, X = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))

    z0, z1 = (max(0, z_range[0]), min(Z, z_range[1])) if z_range else (0, Z)
    y0, y1 = (max(0, y_range[0]), min(Y, y_range[1])) if y_range else (0, Y)
    x0, x1 = (max(0, x_range[0]), min(X, x_range[1])) if x_range else (0, X)
    if not (z0 < z1 and y0 < y1 and x0 < x1):
        raise ValueError(f"Empty ROI: z=[{z0},{z1}), y=[{y0},{y1}), x=[{x0},{x1}) for volume shape {(Z, Y, X)}")

    roi_shape = (z1 - z0, y1 - y0, x1 - x0)
    out_arr = create_output_ome_zarr(
        output_zarr,
        shape_zyx=roi_shape,
        chunks_zyx=(min(128, roi_shape[0]), min(128, roi_shape[1]), min(128, roi_shape[2])),
        dtype="uint8",
        pixel_size_um=pixel_size_um,
        extra_attrs={
            "source_volume": str(input_zarr),
            "roi_zyx_start": [z0, y0, x0],
            "roi_zyx_end": [z1, y1, x1],
            "crop_size_voxels": eff_crop,
            "crop_physical_mm": phys["max_mm"],
            "overlap": overlap,
            "checkpoint": str(ckpt_paths[0]),
            "checkpoints": [str(p) for p in ckpt_paths],
            "ensemble_weights": norm_weights,
        },
    )

    gauss_w = make_gaussian_weight_3d(eff_crop)
    # Global-volume tile coordinates converted to ROI-relative offsets (may be negative for centered/global_lattice!)
    z_starts = [s - z0 for s in resolve_roi_tile_starts(Z, z0, z1, eff_crop, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]
    y_starts_all = [s - y0 for s in resolve_roi_tile_starts(Y, y0, y1, eff_crop, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]
    x_starts_all = [s - x0 for s in resolve_roi_tile_starts(X, x0, x1, eff_crop, stride, tile_mode=tile_mode, lattice_offset=lattice_offset)]

    # Stream in bounded (Y, X) macro-blocks with a rolling Z-buffer of height `eff_crop`
    y_blocks = [(yb, min(roi_shape[1], yb + xy_block_size)) for yb in range(0, roi_shape[1], xy_block_size)]
    x_blocks = [(xb, min(roi_shape[2], xb + xy_block_size)) for xb in range(0, roi_shape[2], xy_block_size)]

    skipped_tiles = 0
    processed_tiles = 0

    total_block_tiles = 0
    for yb0, yb1 in y_blocks:
        ys_blk = [ys for ys in y_starts_all if ys < yb1 and ys + eff_crop > yb0]
        for xb0, xb1 in x_blocks:
            xs_blk = [xs for xs in x_starts_all if xs < xb1 and xs + eff_crop > xb0]
            total_block_tiles += len(z_starts) * len(ys_blk) * len(xs_blk)

    pbar = tqdm(total=total_block_tiles, desc=f"3D Infer z=[{z0},{z1}) [{tile_mode}]")
    for yb0, yb1 in y_blocks:
        ys_blk = [ys for ys in y_starts_all if ys < yb1 and ys + eff_crop > yb0]
        bh = yb1 - yb0
        for xb0, xb1 in x_blocks:
            xs_blk = [xs for xs in x_starts_all if xs < xb1 and xs + eff_crop > xb0]
            bw = xb1 - xb0

            buf_z0 = 0
            buf_z1 = min(roi_shape[0], eff_crop)
            prob_buf = np.zeros((buf_z1 - buf_z0, bh, bw), dtype=np.float32)
            w_buf = np.zeros((buf_z1 - buf_z0, bh, bw), dtype=np.float32)

            def _flush_up_to(new_z0: int) -> None:
                nonlocal buf_z0, buf_z1, prob_buf, w_buf
                flush_n = min(new_z0 - buf_z0, buf_z1 - buf_z0)
                if flush_n > 0:
                    denom = np.where(w_buf[:flush_n] > 0, w_buf[:flush_n], 1.0)
                    slab_u8 = np.clip((prob_buf[:flush_n] / denom) * 255.0, 0.0, 255.0).round().astype(np.uint8)
                    out_arr[buf_z0 : buf_z0 + flush_n, yb0:yb1, xb0:xb1] = slab_u8
                    prob_buf = prob_buf[flush_n:]
                    w_buf = w_buf[flush_n:]
                    buf_z0 += flush_n

            def _ensure_z_capacity(need_z1: int) -> None:
                nonlocal buf_z1, prob_buf, w_buf
                if need_z1 > buf_z1:
                    grow = need_z1 - buf_z1
                    prob_buf = np.concatenate([prob_buf, np.zeros((grow, bh, bw), dtype=np.float32)], axis=0)
                    w_buf = np.concatenate([w_buf, np.zeros((grow, bh, bw), dtype=np.float32)], axis=0)
                    buf_z1 = need_z1

            for zs in z_starts:
                iz0 = max(0, zs)
                iz1 = min(roi_shape[0], zs + eff_crop)
                if iz0 >= iz1:
                    continue
                _flush_up_to(iz0)
                _ensure_z_capacity(iz1)
                bz0 = iz0 - buf_z0
                bz1 = iz1 - buf_z0

                for ys in ys_blk:
                    iy0 = max(ys, yb0)
                    iy1 = min(ys + eff_crop, yb1)
                    if iy0 >= iy1:
                        continue
                    for xs in xs_blk:
                        ix0 = max(xs, xb0)
                        ix1 = min(xs + eff_crop, xb1)
                        if ix0 >= ix1:
                            continue
                        ct_crop = read_subvolume_padded(
                            vol,
                            z0 + zs,
                            z0 + zs + eff_crop,
                            y0 + ys,
                            y0 + ys + eff_crop,
                            x0 + xs,
                            x0 + xs + eff_crop,
                        )
                        if np.count_nonzero(ct_crop) < ct_crop.size * min_nonzero_fraction:
                            skipped_tiles += 1
                            pbar.update(1)
                            continue

                        if len(models_and_norms) == 1 and surface_gate_member_index is None:
                            pred = predict_single_crop(
                                models_and_norms[0][0],
                                ct_crop,
                                device=device,
                                normalization_scheme=models_and_norms[0][1],
                                tta_flips=tta_flips,
                                tta_mode=eff_tta,
                                surface_gate_alpha=surface_gate_alpha,
                            )
                        else:
                            pred = predict_single_crop_ensemble(
                                models_and_norms,
                                ct_crop,
                                device=device,
                                weights=norm_weights,
                                tta_flips=tta_flips,
                                tta_mode=eff_tta,
                                surface_gate_alpha=surface_gate_alpha,
                                surface_gate_member_index=surface_gate_member_index,
                            )
                        w_sub = gauss_w[iz0 - zs : iz1 - zs, iy0 - ys : iy1 - ys, ix0 - xs : ix1 - xs]
                        p_sub = pred[iz0 - zs : iz1 - zs, iy0 - ys : iy1 - ys, ix0 - xs : ix1 - xs]
                        prob_buf[bz0:bz1, iy0 - yb0 : iy1 - yb0, ix0 - xb0 : ix1 - xb0] += p_sub * w_sub
                        w_buf[bz0:bz1, iy0 - yb0 : iy1 - yb0, ix0 - xb0 : ix1 - xb0] += w_sub
                        processed_tiles += 1
                        pbar.update(1)

            _flush_up_to(roi_shape[0])

    pbar.close()

    return {
        "output_zarr": str(output_zarr),
        "roi_shape_zyx": list(roi_shape),
        "roi_zyx_start": [z0, y0, x0],
        "roi_zyx_end": [z1, y1, x1],
        "crop_size": eff_crop,
        "crop_physical_mm": phys["max_mm"],
        "checkpoints": [str(p) for p in ckpt_paths],
        "ensemble_weights": norm_weights,
        "processed_tiles": processed_tiles,
        "skipped_tiles": skipped_tiles,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Whole-volume or z-ROI 3D Ink Detection inference CLI")
    ap.add_argument("--input-zarr", required=True, help="Input OME-Zarr path or S3/HTTPS URL")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        nargs="+",
        required=True,
        help="One or more trained model checkpoints (.pt); multiple checkpoints run fixed-weight crop-local ensemble",
    )
    ap.add_argument(
        "--ensemble-weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional positive ensemble weights matching --checkpoint order (default equal)",
    )
    ap.add_argument("--output-zarr", type=Path, required=True, help="Output OME-Zarr path for uint8 ink volume")
    ap.add_argument("--pixel-size-um", type=float, default=9.362, help="Voxel size in micrometers (enforces <= 2.5 mm)")
    ap.add_argument("--crop-size", type=int, default=None, help="Override crop size in voxels (default from checkpoint)")
    ap.add_argument("--overlap", type=float, default=0.25, help="Adjacent crop overlap fraction for Gaussian blending")
    ap.add_argument("--z-range", type=int, nargs=2, metavar=("Z0", "Z1"), default=None, help="Optional z-ROI [Z0, Z1)")
    ap.add_argument("--y-range", type=int, nargs=2, metavar=("Y0", "Y1"), default=None, help="Optional y-ROI [Y0, Y1)")
    ap.add_argument("--x-range", type=int, nargs=2, metavar=("X0", "X1"), default=None, help="Optional x-ROI [X0, X1)")
    ap.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default 0)")
    ap.add_argument("--tta", action="store_true", help="Enable crop-local 4x 3D flip test-time augmentation")
    ap.add_argument(
        "--tta-mode",
        type=int,
        choices=(1, 4, 8),
        default=None,
        help="Crop-local 3D reflection TTA views: 1 (none), 4 (axis flips), or 8 (full Z2^3 flip group)",
    )
    ap.add_argument("--surface-gate-alpha", type=float, default=0.0, help="Optional crop-local surface gating weight in [0,1]")
    args = ap.parse_args(argv)

    summary = run_volume_inference(
        input_zarr=args.input_zarr,
        checkpoint_path=args.checkpoint,
        output_zarr=args.output_zarr,
        ensemble_weights=args.ensemble_weights,
        pixel_size_um=args.pixel_size_um,
        crop_size=args.crop_size,
        overlap=args.overlap,
        z_range=tuple(args.z_range) if args.z_range else None,
        y_range=tuple(args.y_range) if args.y_range else None,
        x_range=tuple(args.x_range) if args.x_range else None,
        level=args.level,
        tta_flips=args.tta,
        tta_mode=args.tta_mode,
        surface_gate_alpha=args.surface_gate_alpha,
    )
    print(f"Inference complete: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
