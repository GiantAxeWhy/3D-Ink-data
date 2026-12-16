"""Crop-local 3D synchrotron CT physics domain randomization for Round 9 cross-scroll generalization.

Addresses the verified domain shift across Herculaneum synchrotron scans (8.64 um / 9.362 um / 7.91 um,
differing beamline PSF, low-frequency phase/illumination drift, nonlinear contrast response, and detector
noise) while strictly preserving competition rules:
  - 100% crop-local (uses ONLY the current <= 2.5 mm CT cube).
  - Applies anisotropic 3D PSF, smooth 3D multiplicative illumination field, and non-negative Gamma
    BEFORE crop-local normalization (fixing Round 8's inactive Gamma under `robust` normalization).
  - Keeps >= 25% of training samples intensity-clean and caps major physical ops at <= 2 per cube.
  - Preserves exact zero-padded / exterior air voxels (`ct_raw == 0`) through pre-norm physics ops.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.zarr_io import normalize_crop_percentile


@dataclass
class CT3DPhysicsAugConfig:
    """Configuration for Round 9 crop-local 3D synchrotron CT physics domain randomization."""

    enabled: bool = True
    clean_prob: float = 0.25
    max_major_ops: int = 2
    # Pre-normalization physical perturbations (raw non-negative CT intensity)
    p_aniso_psf: float = 0.30
    psf_sigma_range: tuple[float, float] = (0.15, 0.75)
    p_lowfreq_field: float = 0.30
    field_grid_range: tuple[int, int] = (4, 6)
    field_amp: float = 0.06
    p_gamma: float = 0.25
    gamma_range: tuple[float, float] = (0.88, 1.15)
    # Post-normalization detector / contrast perturbations
    p_gain_bias: float = 0.50
    gain_range: tuple[float, float] = (0.90, 1.10)
    bias_range: tuple[float, float] = (-0.06, 0.06)
    p_noise: float = 0.35
    noise_sigma_range: tuple[float, float] = (0.008, 0.040)
    p_unsharp: float = 0.15
    unsharp_alpha_range: tuple[float, float] = (0.15, 0.40)
    # Optional P1 weak layer stripes (disabled by default in first clean R9 pass)
    p_layer_stripes: float = 0.0
    stripe_amp_range: tuple[float, float] = (0.005, 0.020)
    stripe_period_range: tuple[float, float] = (14.0, 42.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _trilinear_upsample_grid(grid: np.ndarray, out_shape: tuple[int, int, int]) -> np.ndarray:
    """Fast pure-NumPy/PyTorch-free separable linear upsampling of a tiny (g, g, g) field to (D, H, W)."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(grid.astype(np.float32, copy=False))[None, None]
    up = F.interpolate(t, size=out_shape, mode="trilinear", align_corners=True)
    return up[0, 0].numpy()


def apply_anisotropic_3d_psf(
    vol_f: np.ndarray,
    sigmas_zyx: tuple[float, float, float],
) -> np.ndarray:
    """Apply independent separable 1D Gaussian blur per axis (models directional beamline PSF)."""
    out = vol_f.astype(np.float32, copy=True)
    for axis, sig in enumerate(sigmas_zyx):
        if sig > 0.05:
            out = gaussian_filter1d(out, sigma=float(sig), axis=axis, mode="nearest", truncate=2.5)
    return out


def apply_lowfreq_multiplicative_field(
    vol_f: np.ndarray,
    rng: np.random.Generator,
    *,
    grid_range: tuple[int, int] = (4, 6),
    amp: float = 0.06,
) -> np.ndarray:
    """Apply smooth 3D multiplicative illumination drift `I'(x) = I(x) * exp(amp * B(x))`."""
    g = int(rng.integers(grid_range[0], grid_range[1] + 1))
    ctrl = rng.standard_normal((g, g, g)).astype(np.float32)
    ctrl -= float(ctrl.mean())
    std = float(ctrl.std())
    if std > 1e-6:
        ctrl /= std
    ctrl = np.clip(ctrl, -2.5, 2.5) / 2.5  # bounded in [-1, 1]
    field = _trilinear_upsample_grid(ctrl, tuple(int(s) for s in vol_f.shape))
    mult = np.exp(float(amp) * field).astype(np.float32)
    return (vol_f * mult).astype(np.float32, copy=False)


def apply_prenorm_gamma(
    vol_f: np.ndarray,
    gamma: float,
    *,
    nonzero_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply smooth non-negative power-law contrast curve prior to `robust` normalization."""
    v_min = float(vol_f[nonzero_mask].min()) if (nonzero_mask is not None and np.any(nonzero_mask)) else float(vol_f.min())
    v_max = float(vol_f[nonzero_mask].max()) if (nonzero_mask is not None and np.any(nonzero_mask)) else float(vol_f.max())
    span = v_max - v_min
    if span <= 1e-6:
        return vol_f.astype(np.float32, copy=False)
    scaled = np.clip((vol_f - v_min) / span, 0.0, 1.0)
    curved = np.power(scaled, float(gamma), dtype=np.float32) * span + v_min
    if nonzero_mask is not None:
        curved = np.where(nonzero_mask, curved, vol_f)
    return curved.astype(np.float32, copy=False)


def apply_ct3d_physics_aug(
    ct_raw: np.ndarray,
    normalization_scheme: str,
    cfg: CT3DPhysicsAugConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run crop-local 3D physics randomization + normalization on a raw CT cube.

    Returns `(ct_norm_float32, meta_dict)` where `ct_norm` is finite float32.
    Exterior zero-padded voxels (`ct_raw == 0`) are preserved cleanly through pre-norm physics ops.
    """
    meta: dict[str, Any] = {"clean": False, "ops": []}

    def _normalize(arr: np.ndarray) -> np.ndarray:
        if normalization_scheme == "percentile":
            return normalize_crop_percentile(arr)
        return normalize_crop_for_dinovol(arr, scheme=normalization_scheme)

    if not cfg.enabled or rng.random() < float(cfg.clean_prob):
        meta["clean"] = True
        return _normalize(ct_raw).astype(np.float32, copy=False), meta

    ct_f = ct_raw.astype(np.float32, copy=True)
    zero_mask = ct_raw == 0
    nonzero_mask = ~zero_mask

    # Choose at most `max_major_ops` among the 3 major physical pre-norm perturbations
    major_candidates: list[str] = []
    if rng.random() < cfg.p_aniso_psf:
        major_candidates.append("aniso_psf")
    if rng.random() < cfg.p_lowfreq_field:
        major_candidates.append("lowfreq_field")
    if rng.random() < cfg.p_gamma:
        major_candidates.append("gamma")

    if len(major_candidates) > cfg.max_major_ops:
        chosen_idx = rng.choice(len(major_candidates), size=int(cfg.max_major_ops), replace=False)
        major_ops = [major_candidates[int(i)] for i in sorted(chosen_idx)]
    else:
        major_ops = major_candidates

    # Preserve physical order: PSF -> low-freq illumination -> nonlinear Gamma -> crop-local norm
    if "aniso_psf" in major_ops:
        sigs = tuple(float(rng.uniform(cfg.psf_sigma_range[0], cfg.psf_sigma_range[1])) for _ in range(3))
        ct_f = apply_anisotropic_3d_psf(ct_f, sigs)
        if np.any(zero_mask):
            ct_f[zero_mask] = 0.0
        meta["ops"].append("aniso_psf")

    if "lowfreq_field" in major_ops:
        ct_f = apply_lowfreq_multiplicative_field(
            ct_f, rng, grid_range=cfg.field_grid_range, amp=cfg.field_amp
        )
        if np.any(zero_mask):
            ct_f[zero_mask] = 0.0
        meta["ops"].append("lowfreq_field")

    if "gamma" in major_ops:
        gamma = float(rng.uniform(cfg.gamma_range[0], cfg.gamma_range[1]))
        ct_f = apply_prenorm_gamma(ct_f, gamma, nonzero_mask=nonzero_mask if np.any(zero_mask) else None)
        if np.any(zero_mask):
            ct_f[zero_mask] = 0.0
        meta["ops"].append("gamma")

    # Crop-local normalization matching model inference
    ct_norm = _normalize(ct_f).astype(np.float32, copy=False)

    # Mild post-norm gain/bias + Gaussian noise + optional mild unsharp / weak stripes
    if rng.random() < cfg.p_gain_bias:
        gain = float(rng.uniform(cfg.gain_range[0], cfg.gain_range[1]))
        bias = float(rng.uniform(cfg.bias_range[0], cfg.bias_range[1]))
        ct_norm = (ct_norm * gain + bias).astype(np.float32, copy=False)
        meta["ops"].append("gain_bias")

    if rng.random() < cfg.p_noise:
        sigma = float(rng.uniform(cfg.noise_sigma_range[0], cfg.noise_sigma_range[1]))
        ct_norm = (ct_norm + rng.normal(0.0, sigma, size=ct_norm.shape).astype(np.float32)).astype(np.float32, copy=False)
        meta["ops"].append("noise")

    if rng.random() < cfg.p_unsharp and "aniso_psf" not in major_ops:
        blur = apply_anisotropic_3d_psf(ct_norm, (0.6, 0.6, 0.6))
        alpha = float(rng.uniform(cfg.unsharp_alpha_range[0], cfg.unsharp_alpha_range[1]))
        ct_norm = (ct_norm + alpha * (ct_norm - blur)).astype(np.float32, copy=False)
        meta["ops"].append("unsharp")

    if cfg.p_layer_stripes > 0.0 and rng.random() < cfg.p_layer_stripes:
        axis = int(rng.integers(0, 3))
        period = float(rng.uniform(cfg.stripe_period_range[0], cfg.stripe_period_range[1]))
        amp = float(rng.uniform(cfg.stripe_amp_range[0], cfg.stripe_amp_range[1]))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        coord = np.arange(ct_norm.shape[axis], dtype=np.float32)
        wave = (amp * np.sin(2.0 * np.pi * coord / period + phase)).astype(np.float32)
        shape = [1, 1, 1]
        shape[axis] = ct_norm.shape[axis]
        ct_norm = (ct_norm + wave.reshape(shape)).astype(np.float32, copy=False)
        meta["ops"].append("layer_stripes")

    if normalization_scheme == "percentile":
        ct_norm = np.clip(ct_norm, 0.0, 1.0).astype(np.float32, copy=False)
    else:
        ct_norm = np.clip(ct_norm, -10.0, 10.0).astype(np.float32, copy=False)

    return ct_norm, meta
