"""Rule-compliant multi-task 3D Residual U-Net (`InkSurfaceResUNet3D`).

Design aligned directly with 3D Ink Detection Prize rules and judging criteria:
- Input: single <= 2.5 mm 3D CT crop `(B, 1, D, H, W)` with crop-local normalization.
- Output:
  1. `ink_logits` `(B, 1, D, H, W)` — primary 3D ink prediction.
  2. `surface_logits` `(B, 1, D, H, W)` — auxiliary recto-surface prediction from the SAME crop
     (explicitly permitted by prize rules: "You may predict intermediate quantities e.g. surfaces
     or fibres from the same crop") to enforce sharp single-sheet localization and prevent
     ink bleeding onto neighboring sheets.
  3. Optional `dino_proj` `(B, dino_dim, D/8, H/8, W/8)` — lightweight feature distillation head
     for Stage-2 guidance from officially whitelisted Hugging Face DINOVOL checkpoints.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


@dataclass
class ModelConfig:
    in_channels: int = 1
    base_channels: int = 32
    channel_mults: tuple[int, ...] = (1, 2, 4, 8, 10)
    blocks_per_stage: tuple[int, ...] = (2, 2, 2, 2, 2)
    dropout: float = 0.05
    predict_surface: bool = True
    dino_distill_dim: int = 0  # Set >0 (e.g. 768 or 864) when enabling DINOVOL distillation
    grad_checkpoint: bool = False  # Enable for 8 GB GPUs (e.g. RTX 2060 Super)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["channel_mults"] = list(self.channel_mults)
        d["blocks_per_stage"] = list(self.blocks_per_stage)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        return cls(
            in_channels=int(d.get("in_channels", 1)),
            base_channels=int(d.get("base_channels", 32)),
            channel_mults=tuple(int(x) for x in d.get("channel_mults", (1, 2, 4, 8, 10))),
            blocks_per_stage=tuple(int(x) for x in d.get("blocks_per_stage", (2, 2, 2, 2, 2))),
            dropout=float(d.get("dropout", 0.05)),
            predict_surface=bool(d.get("predict_surface", True)),
            dino_distill_dim=int(d.get("dino_distill_dim", 0)),
            grad_checkpoint=bool(d.get("grad_checkpoint", False)),
        )


class SqueezeExcite3D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv3d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv3d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3, 4), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.se = SqueezeExcite3D(out_ch)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.skip(x))


class InkSurfaceResUNet3D(nn.Module):
    """Multi-task nnU-Net-style 3D Residual Encoder U-Net for direct volumetric ink detection."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        chs = [self.config.base_channels * m for m in self.config.channel_mults]
        num_stages = len(chs)

        self.stem = nn.Sequential(
            nn.Conv3d(self.config.in_channels, chs[0], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(chs[0], affine=True),
            nn.SiLU(inplace=True),
        )

        # Encoder stages
        self.encoder_stages = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        for i in range(num_stages):
            blocks = [ResBlock3D(chs[i], chs[i], dropout=self.config.dropout if i >= 2 else 0.0)]
            for _ in range(self.config.blocks_per_stage[i] - 1):
                blocks.append(ResBlock3D(chs[i], chs[i], dropout=0.0))
            self.encoder_stages.append(nn.Sequential(*blocks))
            if i < num_stages - 1:
                self.downsamplers.append(
                    nn.Conv3d(chs[i], chs[i + 1], kernel_size=2, stride=2, bias=False)
                )

        # Decoder stages
        self.upsamplers = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        for i in range(num_stages - 2, -1, -1):
            self.upsamplers.append(
                nn.ConvTranspose3d(chs[i + 1], chs[i], kernel_size=2, stride=2, bias=False)
            )
            self.decoder_stages.append(ResBlock3D(chs[i] * 2, chs[i], dropout=0.0))

        # Primary 3D ink head + optional auxiliary recto surface head
        self.ink_head = nn.Sequential(
            nn.Conv3d(chs[0], chs[0], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(chs[0], affine=True),
            nn.SiLU(inplace=True),
            nn.Conv3d(chs[0], 1, kernel_size=1),
        )
        self.surface_head = (
            nn.Sequential(
                nn.Conv3d(chs[0], chs[0] // 2, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(chs[0] // 2, affine=True),
                nn.SiLU(inplace=True),
                nn.Conv3d(chs[0] // 2, 1, kernel_size=1),
            )
            if self.config.predict_surface
            else None
        )

        # Optional Stage-2 DINOVOL stride-8 feature alignment projector (encoder stage 3 == /8)
        self.dino_head = (
            nn.Conv3d(chs[min(3, num_stages - 1)], self.config.dino_distill_dim, kernel_size=1)
            if self.config.dino_distill_dim > 0
            else None
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        use_ckpt = bool(self.config.grad_checkpoint and self.training and torch.is_grad_enabled())
        skips: list[torch.Tensor] = []
        h = self.stem(x)
        for i, stage in enumerate(self.encoder_stages):
            h = grad_ckpt(stage, h, use_reentrant=False) if use_ckpt else stage(h)
            skips.append(h)
            if i < len(self.downsamplers):
                h = self.downsamplers[i](h)

        dino_feat = self.dino_head(skips[min(3, len(skips) - 1)]) if self.dino_head is not None else None

        for up, dec, skip in zip(self.upsamplers, self.decoder_stages, reversed(skips[:-1])):
            h = up(h)
            if h.shape[2:] != skip.shape[2:]:
                h = F.interpolate(h, size=skip.shape[2:], mode="trilinear", align_corners=False)
            cat = torch.cat([h, skip], dim=1)
            h = grad_ckpt(dec, cat, use_reentrant=False) if use_ckpt else dec(cat)

        out: dict[str, torch.Tensor] = {"ink_logits": self.ink_head(h)}
        if self.surface_head is not None:
            out["surface_logits"] = self.surface_head(h)
        if dino_feat is not None:
            out["dino_proj"] = dino_feat
        return out
