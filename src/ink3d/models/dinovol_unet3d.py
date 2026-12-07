"""Hybrid DINOVOL-3D + Multi-Scale 3D FPN-UNet (`DinovolInkUNet3D`).

Combines the officially whitelisted Vesuvius Challenge 8-9.6 um DINOVOL 3D foundation model
(305k-step pretrained `deeper` 3D CNN skips + Mixed-RoPE 3D EVA-ViT tokens) with a lightweight
multi-scale 3D Residual FPN-UNet decoder predicting both:
  1. `ink_logits` (B, 1, D, H, W) — sheet-localized 3D ink logits.
  2. `surface_logits` (B, 1, D, H, W) — auxiliary 3D recto surface logits from the SAME crop.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from ink3d.models.resunet3d import ResBlock3D


@dataclass
class DinovolInkConfig:
    dinovol_model_config: dict[str, Any]
    normalization_scheme: str = "robust"
    decoder_channels: tuple[int, int, int, int] = (192, 128, 64, 32)
    dropout: float = 0.05
    predict_surface: bool = True
    grad_checkpoint: bool = True
    crop_size: tuple[int, int, int] = (128, 128, 128)
    dinovol_source: str = "scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["decoder_channels"] = list(self.decoder_channels)
        d["crop_size"] = list(self.crop_size)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DinovolInkConfig":
        return cls(
            dinovol_model_config=dict(d["dinovol_model_config"]),
            normalization_scheme=str(d.get("normalization_scheme", "robust")),
            decoder_channels=tuple(int(x) for x in d.get("decoder_channels", (192, 128, 64, 32))),
            dropout=float(d.get("dropout", 0.05)),
            predict_surface=bool(d.get("predict_surface", True)),
            grad_checkpoint=bool(d.get("grad_checkpoint", True)),
            crop_size=tuple(int(x) for x in d.get("crop_size", (128, 128, 128))),
            dinovol_source=str(d.get("dinovol_source", "")),
        )


class DinovolInkUNet3D(nn.Module):
    """Multi-scale 3D FPN-UNet decoder over pretrained DINOVOL 8-9.6 um backbone."""

    def __init__(
        self,
        config: DinovolInkConfig,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        if backbone is None:
            from ink3d.dinovol.loader import build_dinovol_backbone

            backbone = build_dinovol_backbone(
                config.dinovol_model_config,
                grad_checkpointing=config.grad_checkpoint,
            )
        self.backbone = backbone

        # Ensure crop geometry and CNN skip extraction are configured
        cs = tuple(int(v) for v in config.crop_size)
        ps = tuple(int(v) for v in self.backbone.patch_size)
        self.patch_size = ps
        self.backbone.global_crops_size = cs
        self.backbone.local_crops_size = cs
        self.backbone.global_ref_feat_shape = tuple(s // p for s, p in zip(cs, ps))
        self.backbone.local_ref_feat_shape = self.backbone.global_ref_feat_shape

        down_proj = getattr(self.backbone, "down_projection", None)
        skip_chs = tuple(int(c) for c in getattr(down_proj, "skip_channels", ()))
        self.has_embed_skips = len(skip_chs) == 4
        if self.has_embed_skips:
            self.backbone.return_embed_skips = True
            s0_ch, s1_ch, s2_ch, s3_ch = skip_chs  # e.g. (16, 48, 128, 192) at (/1, /2, /4, /8)
        else:
            s0_ch, s1_ch, s2_ch, s3_ch = (0, 0, 0, 0)

        embed_dim = int(self.backbone.embed_dim)  # 288 for dinovol_ps8_9.6um_101626
        c3, c2, c1, c0 = config.decoder_channels  # (192, 128, 64, 32)

        # Lightweight local 3D detail encoder on raw CT at /1 and /2 (complements frozen ViT)
        self.local_stem = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.SiLU(inplace=True),
            ResBlock3D(16, 16),
        )

        # Fuse /8 ViT semantic tokens (embed_dim) + /8 CNN skip (s3_ch)
        self.bottleneck = ResBlock3D(embed_dim + s3_ch, c3, dropout=config.dropout)

        # /8 -> /4
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2, bias=False)
        self.dec2 = ResBlock3D(c2 + s2_ch, c2, dropout=config.dropout * 0.5)

        # /4 -> /2
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2, bias=False)
        self.dec1 = ResBlock3D(c1 + s1_ch, c1, dropout=0.0)

        # /2 -> /1 (fuse pretrained /1 CNN skip + local 3D detail stem)
        self.up0 = nn.ConvTranspose3d(c1, c0, kernel_size=2, stride=2, bias=False)
        self.dec0 = ResBlock3D(c0 + s0_ch + 16, c0, dropout=0.0)

        self.ink_head = nn.Sequential(
            nn.Conv3d(c0, c0, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(c0, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv3d(c0, 1, kernel_size=1),
        )
        self.surface_head = (
            nn.Sequential(
                nn.Conv3d(c0, c0 // 2, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(c0 // 2, affine=True),
                nn.SiLU(inplace=True),
                nn.Conv3d(c0 // 2, 1, kernel_size=1),
            )
            if config.predict_surface
            else None
        )

        self._backbone_frozen = False

    @classmethod
    def from_pretrained_dinovol(
        cls,
        dinovol_checkpoint: str | Path,
        *,
        crop_size: tuple[int, int, int] = (128, 128, 128),
        decoder_channels: tuple[int, int, int, int] = (192, 128, 64, 32),
        grad_checkpoint: bool = True,
        freeze_backbone: bool = True,
        unfreeze_last_blocks: int = 0,
    ) -> "DinovolInkUNet3D":
        from ink3d.dinovol.loader import load_dinovol_backbone

        loaded = load_dinovol_backbone(
            dinovol_checkpoint,
            grad_checkpointing=grad_checkpoint,
            return_embed_skips=True,
            crop_size=crop_size,
        )
        cfg = DinovolInkConfig(
            dinovol_model_config=loaded.model_config,
            normalization_scheme=loaded.normalization_scheme,
            decoder_channels=decoder_channels,
            grad_checkpoint=grad_checkpoint,
            crop_size=crop_size,
            dinovol_source=str(Path(dinovol_checkpoint).name),
        )
        model = cls(cfg, backbone=loaded.backbone)
        model.set_backbone_trainable(freeze_all=freeze_backbone, unfreeze_last_blocks=unfreeze_last_blocks)
        return model

    def set_backbone_trainable(self, *, freeze_all: bool = True, unfreeze_last_blocks: int = 0) -> None:
        """Freeze entire DINOVOL backbone (Phase 2A) or unfreeze last N blocks + norm (Phase 2B)."""
        for p in self.backbone.parameters():
            p.requires_grad_(not freeze_all)
        self._backbone_frozen = freeze_all and (unfreeze_last_blocks <= 0)

        if freeze_all and unfreeze_last_blocks > 0:
            blocks = getattr(self.backbone, "blocks", [])
            for blk in list(blocks)[-unfreeze_last_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for norm_attr in ("norm", "fc_norm"):
                mod = getattr(self.backbone, norm_attr, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad_(True)
            # Also unfreeze last 2 CNN stages for fine sheet/ink adaptation
            dp = getattr(self.backbone, "down_projection", None)
            if dp is not None and hasattr(dp, "stages"):
                for st in list(dp.stages)[-2:]:
                    for p in st.parameters():
                        p.requires_grad_(True)
            self._backbone_frozen = False

    def train(self, mode: bool = True) -> "DinovolInkUNet3D":
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def _run_block(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.config.grad_checkpoint and self.training and torch.is_grad_enabled():
            return grad_ckpt(mod, x, use_reentrant=False)
        return mod(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        B, _, D, H, W = x.shape
        ps = self.patch_size
        grid_d, grid_h, grid_w = D // ps[0], H // ps[1], W // ps[2]

        if self._backbone_frozen:
            with torch.no_grad():
                feats = self.backbone.forward_features(x, masks=None, view_kind="global")
        else:
            feats = self.backbone.forward_features(x, masks=None, view_kind="global")

        tokens = feats["x_norm_patchtokens"]  # (B, gd*gh*gw, C)
        token_grid = tokens.transpose(1, 2).reshape(B, tokens.shape[-1], grid_d, grid_h, grid_w).contiguous()

        skips = feats.get("embed_skips") if self.has_embed_skips else None
        local0 = self._run_block(self.local_stem, x)

        if skips is not None and len(skips) == 4:
            s0, s1, s2, s3 = skips
            h = self._run_block(self.bottleneck, torch.cat([token_grid, s3.to(token_grid.dtype)], dim=1))
            h = self.up2(h)
            if h.shape[2:] != s2.shape[2:]:
                h = F.interpolate(h, size=s2.shape[2:], mode="trilinear", align_corners=False)
            h = self._run_block(self.dec2, torch.cat([h, s2.to(h.dtype)], dim=1))

            h = self.up1(h)
            if h.shape[2:] != s1.shape[2:]:
                h = F.interpolate(h, size=s1.shape[2:], mode="trilinear", align_corners=False)
            h = self._run_block(self.dec1, torch.cat([h, s1.to(h.dtype)], dim=1))

            h = self.up0(h)
            if h.shape[2:] != s0.shape[2:]:
                h = F.interpolate(h, size=s0.shape[2:], mode="trilinear", align_corners=False)
            h = self._run_block(self.dec0, torch.cat([h, s0.to(h.dtype), local0.to(h.dtype)], dim=1))
        else:
            h = self._run_block(self.bottleneck, token_grid)
            h = self._run_block(self.dec2, self.up2(h))
            h = self._run_block(self.dec1, self.up1(h))
            h = self.up0(h)
            if h.shape[2:] != local0.shape[2:]:
                h = F.interpolate(h, size=local0.shape[2:], mode="trilinear", align_corners=False)
            h = self._run_block(self.dec0, torch.cat([h, local0.to(h.dtype)], dim=1))

        out: dict[str, torch.Tensor] = {"ink_logits": self.ink_head(h)}
        if self.surface_head is not None:
            out["surface_logits"] = self.surface_head(h)
        return out
