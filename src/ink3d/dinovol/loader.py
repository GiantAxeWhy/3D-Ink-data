"""Pure-PyTorch loader for officially whitelisted Vesuvius Challenge DINOVOL checkpoints.

Adapted from ScrollPrize/villa/dinovol (MIT / Apache-2.0) with zero C++ (`vc_reader`) dependencies.
Explicitly permitted under the 3D Ink Detection Prize rules:
  "The one exception is the DINOVOL checkpoints released by the Vesuvius Challenge team
   on Hugging Face: you may use them in any of these ways even if they were trained on
   reserved regions."
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

DEFAULT_DINOVOL_REPO = "scrollprize/dinovol_8um_ps192_102126"
DEFAULT_DINOVOL_FILE = "teacher_step_640000.pt"

_BACKBONE_DEFAULTS = {
    "attention_type": "full",
    "attention_backend": None,
    "input_channels": 1,
    "global_crops_size": (256, 256, 256),
    "local_crops_size": None,
    "embed_dim": 864,
    "patch_size": (16, 16, 16),
    "embedding_type": "default",
    "deeper_embed_batch_chunk_size": 1,
    "deeper_embed_stage_channels": None,
    "deeper_embed_stage_strides": None,
    "deeper_embed_stem_channels": None,
    "deeper_embed_stem_type": None,
    "deeper_embed_depth_per_level": None,
    "deeper_embed_use_stem": True,
    "deeper_embed_final_projection": True,
    "deeper_embed_channels_last": False,
    "depth": 24,
    "num_heads": 16,
    "qkv_bias": True,
    "qkv_fused": False,
    "mlp_ratio": 8.0 / 3.0,
    "swiglu_mlp": True,
    "scale_mlp": True,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.0,
    "drop_path_uniform": False,
    "init_values": None,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": False,
    "grad_checkpointing": False,
    "block_chunks": 0,
}

_BACKBONE_DEFAULTS_V2 = {
    **_BACKBONE_DEFAULTS,
    "qkv_fused": True,
    "drop_path_rate": 0.3,
    "init_values": 1e-5,
}

_BACKBONE_DEFAULTS_V3 = {
    **_BACKBONE_DEFAULTS_V2,
    "qkv_bias": False,
    "mlp_ratio": 2.0,
    "scale_mlp": False,
    "untie_global_and_local_cls_norm": True,
}

_ROPE_KWARG_CONFIG_KEYS = {
    "base": "rope_base",
    "min_period": "rope_min_period",
    "max_period": "rope_max_period",
    "normalize_coords": "rope_normalize_coords",
    "shift_coords": "rope_shift_coords",
    "jitter_coords": "rope_jitter_coords",
    "rescale_coords": "rope_rescale_coords",
    "dtype": "rope_dtype",
}
_ROPE_KWARG_FALLBACK_KEYS = {k: f"pos_embed_{v}" for k, v in _ROPE_KWARG_CONFIG_KEYS.items()}
_ROPE_KWARG_DEFAULTS = {"base": 100.0, "normalize_coords": "separate", "rescale_coords": 2.0}
_ROPE_DTYPE_ALIASES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def _as_3tuple(value: int | Tuple[int, int, int]) -> Tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    res = tuple(int(v) for v in value)
    if len(res) != 3:
        raise ValueError(f"Expected 3-tuple, got {res}")
    return res


def _resolve_backbone_defaults(config: Mapping[str, Any]) -> Mapping[str, Any]:
    mt = str(config.get("model_type") or "").strip().lower()
    if mt == "v3":
        return _BACKBONE_DEFAULTS_V3
    if mt == "v2":
        return _BACKBONE_DEFAULTS_V2
    return _BACKBONE_DEFAULTS


def _resolve_rope_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    rope_kwargs = dict(config.get("rope_kwargs") or {})
    for rk, ck in _ROPE_KWARG_CONFIG_KEYS.items():
        if rk in rope_kwargs:
            continue
        fk = _ROPE_KWARG_FALLBACK_KEYS[rk]
        if ck in config:
            rope_kwargs[rk] = config[ck]
        elif fk in config:
            rope_kwargs[rk] = config[fk]
    for rk, dv in _ROPE_KWARG_DEFAULTS.items():
        rope_kwargs.setdefault(rk, dv)
    if "dtype" in rope_kwargs and isinstance(rope_kwargs["dtype"], str):
        rope_kwargs["dtype"] = _ROPE_DTYPE_ALIASES[rope_kwargs["dtype"].strip().lower()]
    return rope_kwargs


def _resolve_rope_impl(config: Mapping[str, Any], rope_kwargs: Mapping[str, Any]) -> tuple[type[nn.Module], dict[str, Any]]:
    from ink3d.dinovol.rope import MixedRopePositionEmbedding, RopePositionEmbedding

    aliases = {
        "axial": RopePositionEmbedding,
        "default": RopePositionEmbedding,
        "mixed": MixedRopePositionEmbedding,
        "mixed_learnable": MixedRopePositionEmbedding,
    }
    resolved = dict(rope_kwargs)
    mt = str(config.get("model_type") or "").strip().lower()
    default_rope = "mixed" if mt == "v2" else "axial"
    rt = config.get("rope_type", config.get("pos_embed_rope_type"))
    if rt is None:
        rt = resolved.pop("type", resolved.pop("rope_type", default_rope))
    if isinstance(rt, str):
        return aliases[rt.strip().lower()], resolved
    return rt, resolved


def build_dinovol_backbone(config: Mapping[str, Any], *, grad_checkpointing: bool = False) -> nn.Module:
    from ink3d.dinovol.dinov2_eva import Eva, EvaWithChunking

    defaults = _resolve_backbone_defaults(config)
    bcfg = {k: config.get(k, v) for k, v in defaults.items()}
    if "num_reg_tokens" not in config and "num_register_tokens" in config:
        bcfg["num_reg_tokens"] = int(config["num_register_tokens"])

    rope_kwargs = _resolve_rope_kwargs(config)
    rope_impl, rope_kwargs = _resolve_rope_impl(config, rope_kwargs)
    global_crops_size = _as_3tuple(bcfg["global_crops_size"])
    local_crops_size = _as_3tuple(bcfg["local_crops_size"] or global_crops_size)
    patch_size = _as_3tuple(bcfg["patch_size"])
    block_chunks = int(bcfg["block_chunks"])

    # Disable cuDNN-only attention override so Turing GPUs (RTX 2060S) fall back cleanly to SDPA
    bcfg["attention_backend"] = None
    bcfg["deeper_embed_channels_last"] = False
    bcfg["grad_checkpointing"] = bool(grad_checkpointing)

    cls = EvaWithChunking if block_chunks > 0 else Eva
    kwargs = dict(bcfg)
    kwargs.update(
        {
            "global_crops_size": global_crops_size,
            "local_crops_size": local_crops_size,
            "patch_size": patch_size,
            "rope_impl": rope_impl,
            "rope_kwargs": rope_kwargs,
        }
    )
    kwargs.pop("block_chunks", None)
    kwargs.pop("model_type", None)
    kwargs.pop("rope_type", None)
    if cls is EvaWithChunking:
        kwargs["block_chunks"] = block_chunks
    return cls(**kwargs)


def normalize_crop_for_dinovol(
    crop: np.ndarray,
    scheme: str = "robust",
    intensity_properties: dict[str, Any] | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Strictly crop-local pure-NumPy implementation of Dinovol normalization schemes."""
    arr = np.asarray(crop, dtype=np.float32)
    s = (scheme or "robust").strip().lower()
    if s == "none":
        return arr
    if s in ("minmax", "rescale_to_01"):
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < eps:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)
    if s == "zscore":
        mu, sd = float(arr.mean()), float(arr.std())
        return ((arr - mu) / max(sd, eps)).astype(np.float32, copy=False)
    if s == "ct" and intensity_properties:
        p_lo = float(intensity_properties["percentile_00_5"])
        p_hi = float(intensity_properties["percentile_99_5"])
        mu = float(intensity_properties["mean"])
        sd = max(float(intensity_properties["std"]), eps)
        return ((np.clip(arr, p_lo, p_hi) - mu) / sd).astype(np.float32, copy=False)
    if s == "robust_mad":
        # Exact upstream vc_reader robust normalization: clip [p1, p99] then (x - med) / (1.4826 * MAD)
        lo, hi = np.percentile(arr, [1.0, 99.0])
        clipped = np.clip(arr, float(lo), float(hi))
        med = float(np.median(clipped))
        mad = float(np.median(np.abs(clipped - med)))
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale < eps:
            sd = float(arr.std())
            if np.isfinite(sd) and sd >= eps:
                scale = sd
            elif np.isfinite(float(hi - lo)) and abs(float(hi - lo)) / 2.0 >= eps:
                scale = abs(float(hi - lo)) / 2.0
            else:
                scale = 1.0
        return ((clipped - med) / scale).astype(np.float32, copy=False)
    # Default "robust": crop-local median / IQR (empirically +1.5-2.6 AUC over unmasked MAD on masked CT crops)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    scale = iqr if iqr > eps else max(float(arr.std()), eps)
    out = (arr - float(q50)) / scale
    return np.clip(out, -10.0, 10.0).astype(np.float32, copy=False)


@dataclass
class LoadedDinovolBackbone:
    backbone: nn.Module
    model_config: dict[str, Any]
    dataset_config: dict[str, Any]
    normalization_scheme: str
    embed_dim: int
    patch_size: tuple[int, int, int]
    embedding_type: str
    skip_channels: tuple[int, ...]
    dense_head: nn.Module | None = None


def load_dinovol_backbone(
    checkpoint_path: str | Path,
    *,
    grad_checkpointing: bool = True,
    return_embed_skips: bool = True,
    crop_size: tuple[int, int, int] = (128, 128, 128),
) -> LoadedDinovolBackbone:
    """Load an official Vesuvius Challenge DINOVOL teacher backbone from `.pt`."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    model_cfg = dict(cfg.get("model") or {})
    dataset_cfg = dict(cfg.get("dataset") or {})

    # Extract backbone state dict (supports teacher-only or full student/teacher checkpoints)
    state: dict[str, Any] | None = None
    for branch in ("teacher", "student", "model", "backbone"):
        sub = ckpt.get(branch)
        if isinstance(sub, dict):
            extracted = {
                (k[len("backbone.") :] if k.startswith("backbone.") else k): v
                for k, v in sub.items()
                if k.startswith("backbone.") or branch == "backbone"
            }
            if extracted:
                state = extracted
                break
    if state is None and isinstance(ckpt, dict):
        # Raw flat state dict
        extracted = {
            (k[len("backbone.") :] if k.startswith("backbone.") else k): v
            for k, v in ckpt.items()
            if isinstance(v, torch.Tensor)
        }
        if extracted:
            state = extracted
    if not state:
        raise ValueError(f"Could not locate backbone state_dict in {checkpoint_path}; top keys={list(ckpt.keys())}")

    # Infer minimal config if teacher-only checkpoint stripped `config`
    if not model_cfg:
        raise ValueError(f"Checkpoint {checkpoint_path} has no embedded `config.model`; keys={list(ckpt.keys())}")

    backbone = build_dinovol_backbone(model_cfg, grad_checkpointing=grad_checkpointing)
    missing, unexpected = backbone.load_state_dict(state, strict=False)
    # Only allow harmless extra keys if unchunked/norm differences; warn or fail on core mismatches
    core_missing = [k for k in missing if not k.endswith("_norm.weight") and not k.endswith("_norm.bias")]
    if core_missing or unexpected:
        raise RuntimeError(
            f"DINOVOL state_dict mismatch! missing={core_missing[:8]} (total {len(core_missing)}), "
            f"unexpected={unexpected[:8]} (total {len(unexpected)})"
        )

    # Configure target crop spatial shape cleanly
    backbone.global_crops_size = crop_size
    backbone.local_crops_size = crop_size
    ps = tuple(int(v) for v in backbone.patch_size)
    backbone.global_ref_feat_shape = tuple(s // p for s, p in zip(crop_size, ps))
    backbone.local_ref_feat_shape = backbone.global_ref_feat_shape

    down_proj = getattr(backbone, "down_projection", None)
    skip_channels = tuple(int(c) for c in getattr(down_proj, "skip_channels", ()))
    if return_embed_skips and skip_channels:
        backbone.return_embed_skips = True

    from ink3d.dinovol.dense_head import build_dense_head_from_checkpoint

    dense_head = build_dense_head_from_checkpoint(
        ckpt,
        token_dim=int(backbone.embed_dim),
        skip_channels=skip_channels,
    )

    norm_scheme = str(dataset_cfg.get("normalization_scheme") or "robust").strip().lower()
    return LoadedDinovolBackbone(
        backbone=backbone,
        model_config=model_cfg,
        dataset_config=dataset_cfg,
        normalization_scheme=norm_scheme,
        embed_dim=int(backbone.embed_dim),
        patch_size=ps,
        embedding_type=str(model_cfg.get("embedding_type", "default")).strip().lower(),
        skip_channels=skip_channels,
        dense_head=dense_head,
    )
