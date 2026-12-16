"""Hybrid DINOVOL-3D + Pretrained PointDenseHead + Multi-Scale 3D FPN-UNet (`DinovolInkUNet3D`).

Supports ALL officially whitelisted Vesuvius Challenge 8-9.6 um DINOVOL 3D foundation models:
  - `scrollprize/dinovol_8um_ps192_102126/teacher_step_640000.pt` (v3, 640k steps, 480-d, 3 skips + 384-d PointDenseHead)
  - `scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt` (v2, 305k steps, 288-d, 4 skips + 256-d PointDenseHead)

Key Round 3 architectural upgrade:
  1. Preserves and runs the pretrained `PointDenseHead` (`fpn`, `trunk`, `obj_proj` 64-d sheet/fiber
     subspace, and `ink_proj` 32-d cross-scroll semantic ink subspace) densely at `/2` resolution.
  2. Adds a clean residual pretrained-subspace ink shortcut (`dh_ink_shortcut`) directly from
     `[ink_emb, obj_emb, trunk_proj]` to full-res `ink_logits`, giving strong cross-scroll signal
     from Epoch 1 while preventing overfitting.
  3. Dynamically fuses any 3-skip (`/1, /2, /4`) or 4-skip (`/1, /2, /4, /8`) CNN pyramid with the
     3D Residual FPN-UNet decoder + raw-CT local stem to produce voxel-accurate `ink_logits` and
     auxiliary `surface_logits` from the SAME <= 2.5 mm crop.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from ink3d.dinovol.dense_head import PointDenseHead
from ink3d.models.resunet3d import ResBlock3D


@dataclass
class DinovolInkConfig:
    dinovol_model_config: dict[str, Any]
    normalization_scheme: str = "robust"
    decoder_channels: tuple[int, int, int, int] = (192, 128, 64, 32)
    dropout: float = 0.08
    predict_surface: bool = True
    grad_checkpoint: bool = True
    crop_size: tuple[int, int, int] = (128, 128, 128)
    dinovol_source: str = "scrollprize/dinovol_8um_ps192_102126/teacher_step_640000.pt"
    dense_head_config: dict[str, Any] | None = None
    dense_head_z_chunk: int = 16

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
            dropout=float(d.get("dropout", 0.08)),
            predict_surface=bool(d.get("predict_surface", True)),
            grad_checkpoint=bool(d.get("grad_checkpoint", True)),
            crop_size=tuple(int(x) for x in d.get("crop_size", (128, 128, 128))),
            dinovol_source=str(d.get("dinovol_source", "")),
            dense_head_config=dict(d["dense_head_config"]) if d.get("dense_head_config") else None,
            dense_head_z_chunk=int(d.get("dense_head_z_chunk", 16)),
        )


class DinovolInkUNet3D(nn.Module):
    """Multi-scale 3D FPN-UNet + Pretrained PointDenseHead decoder over DINOVOL 8-9.6 um backbone."""

    def __init__(
        self,
        config: DinovolInkConfig,
        backbone: nn.Module | None = None,
        dense_head: PointDenseHead | None = None,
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

        cs = tuple(int(v) for v in config.crop_size)
        ps = tuple(int(v) for v in self.backbone.patch_size)
        self.patch_size = ps
        self.backbone.global_crops_size = cs
        self.backbone.local_crops_size = cs
        self.backbone.global_ref_feat_shape = tuple(s // p for s, p in zip(cs, ps))
        self.backbone.local_ref_feat_shape = self.backbone.global_ref_feat_shape

        down_proj = getattr(self.backbone, "down_projection", None)
        skip_chs = tuple(int(c) for c in getattr(down_proj, "skip_channels", ()))
        self.skip_channels = skip_chs
        self.num_skips = len(skip_chs)
        self.has_embed_skips = self.num_skips in (3, 4)
        if self.has_embed_skips:
            self.backbone.return_embed_skips = True

        # Map CNN skip channels by spatial scale:
        # 4 skips (305k v2): (s0@/1, s1@/2, s2@/4, s3@/8)
        # 3 skips (640k v3): (s0@/1, s1@/2, s2@/4), no /8 skip (s3_ch=0)
        if self.num_skips == 4:
            s0_ch, s1_ch, s2_ch, s3_ch = skip_chs
        elif self.num_skips == 3:
            s0_ch, s1_ch, s2_ch = skip_chs
            s3_ch = 0
        else:
            s0_ch, s1_ch, s2_ch, s3_ch = (0, 0, 0, 0)

        # Optional pretrained PointDenseHead (exposes 32-d ink_proj + 64-d obj_proj + trunk + fpn)
        if dense_head is not None:
            self.dense_head: PointDenseHead | None = dense_head
            if self.config.dense_head_config is None:
                self.config.dense_head_config = dense_head.config_dict()
        elif config.dense_head_config is not None:
            self.dense_head = PointDenseHead.from_config_dict(config.dense_head_config)
        else:
            self.dense_head = None

        embed_dim = int(self.backbone.embed_dim)  # 480 for 640k v3, 288 for 305k v2
        c3, c2, c1, c0 = config.decoder_channels  # (192, 128, 64, 32)

        # Pretrained PointDenseHead fusion modules at /2 resolution
        if self.dense_head is not None:
            dh_trunk_proj_ch = 64
            self.dh_trunk_proj = nn.Sequential(
                nn.Conv3d(self.dense_head.hidden_dim, dh_trunk_proj_ch, kernel_size=1, bias=False),
                nn.InstanceNorm3d(dh_trunk_proj_ch, affine=True),
                nn.SiLU(inplace=True),
            )
            dh_total_ch = self.dense_head.ink_dim + self.dense_head.out_dim + dh_trunk_proj_ch + self.dense_head.fpn_dim
            self.dh_fuse = nn.Sequential(
                nn.Conv3d(dh_total_ch, 96, kernel_size=1, bias=False),
                nn.InstanceNorm3d(96, affine=True),
                nn.SiLU(inplace=True),
            )
            # Clean residual linear readout directly from pretrained [ink(32), obj(64), trunk_proj(64)]
            self.dh_ink_shortcut = nn.Conv3d(
                self.dense_head.ink_dim + self.dense_head.out_dim + dh_trunk_proj_ch,
                1,
                kernel_size=1,
            )
            nn.init.zeros_(self.dh_ink_shortcut.bias)
            dh_extra_c1 = 96
        else:
            self.dh_trunk_proj = None
            self.dh_fuse = None
            self.dh_ink_shortcut = None
            dh_extra_c1 = 0

        # Lightweight local 3D detail stem on raw CT at /1
        self.local_stem = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.SiLU(inplace=True),
            ResBlock3D(16, 16),
        )

        # /8 ViT semantic tokens (+ /8 skip if present)
        self.bottleneck = ResBlock3D(embed_dim + s3_ch, c3, dropout=config.dropout)

        # /8 -> /4
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2, bias=False)
        self.dec2 = ResBlock3D(c2 + s2_ch, c2, dropout=config.dropout * 0.5)

        # /4 -> /2 (fuses /2 CNN skip + pretrained PointDenseHead [ink + obj + trunk + fpn])
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2, bias=False)
        self.dec1 = ResBlock3D(c1 + s1_ch + dh_extra_c1, c1, dropout=config.dropout * 0.25)

        # /2 -> /1 (fuses /1 CNN skip + raw-CT local stem)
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
        self._dense_head_frozen = False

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
        use_dense_head: bool = True,
        freeze_dense_head: bool = True,
    ) -> "DinovolInkUNet3D":
        from ink3d.dinovol.loader import load_dinovol_backbone

        loaded = load_dinovol_backbone(
            dinovol_checkpoint,
            grad_checkpointing=grad_checkpoint,
            return_embed_skips=True,
            crop_size=crop_size,
        )
        dh = loaded.dense_head if use_dense_head else None
        cfg = DinovolInkConfig(
            dinovol_model_config=loaded.model_config,
            normalization_scheme=loaded.normalization_scheme,
            decoder_channels=decoder_channels,
            grad_checkpoint=grad_checkpoint,
            crop_size=crop_size,
            dinovol_source=str(Path(dinovol_checkpoint).name),
            dense_head_config=dh.config_dict() if dh is not None else None,
        )
        model = cls(cfg, backbone=loaded.backbone, dense_head=dh)
        model.set_backbone_trainable(
            freeze_all=freeze_backbone,
            unfreeze_last_blocks=unfreeze_last_blocks,
            freeze_dense_head=freeze_dense_head,
        )
        return model

    def set_backbone_trainable(
        self,
        *,
        freeze_all: bool = True,
        unfreeze_last_blocks: int = 0,
        freeze_dense_head: bool | None = None,
        unfreeze_vit_blocks: int | None = None,
        unfreeze_cnn_stages: int | None = None,
        unfreeze_norm: bool | None = None,
    ) -> None:
        """Control DINOVOL backbone & dense_head trainability with decoupled ViT/CNN/norm switches.

        Legacy behavior (`unfreeze_vit_blocks is None and unfreeze_cnn_stages is None`):
          `unfreeze_last_blocks > 0` unfreezes last N ViT blocks, top norms, and last 2 CNN stages.
        Round 9 decoupled behavior (when either `unfreeze_vit_blocks` or `unfreeze_cnn_stages` is set):
          Unfreezes ONLY the explicitly requested counts of ViT blocks, CNN stages, and top norms
          (so `unfreeze_vit_blocks=1, unfreeze_cnn_stages=0` NEVER secretly unfreezes CNN stages!).
        """
        decoupled = (
            unfreeze_vit_blocks is not None
            or unfreeze_cnn_stages is not None
            or unfreeze_norm is not None
        )
        vit_n = int(unfreeze_vit_blocks or 0) if decoupled else int(unfreeze_last_blocks)
        cnn_n = int(unfreeze_cnn_stages or 0) if decoupled else (2 if unfreeze_last_blocks > 0 else 0)
        norm_on = bool(unfreeze_norm) if (decoupled and unfreeze_norm is not None) else (
            (not decoupled) and unfreeze_last_blocks > 0
        )

        for p in self.backbone.parameters():
            p.requires_grad_(not freeze_all)

        any_bb_unfrozen = (not freeze_all)
        if freeze_all:
            if vit_n > 0:
                blocks = getattr(self.backbone, "blocks", [])
                for blk in list(blocks)[-vit_n:]:
                    for p in blk.parameters():
                        p.requires_grad_(True)
                    any_bb_unfrozen = True
            if norm_on:
                for norm_attr in ("norm", "fc_norm"):
                    mod = getattr(self.backbone, norm_attr, None)
                    if mod is not None:
                        for p in mod.parameters():
                            p.requires_grad_(True)
                        any_bb_unfrozen = True
            if cnn_n > 0:
                dp = getattr(self.backbone, "down_projection", None)
                if dp is not None and hasattr(dp, "stages"):
                    for st in list(dp.stages)[-cnn_n:]:
                        for p in st.parameters():
                            p.requires_grad_(True)
                        any_bb_unfrozen = True

        self._backbone_frozen = freeze_all and (not any_bb_unfrozen)

        if self.dense_head is not None:
            if freeze_dense_head is None:
                # Default: freeze dense_head when backbone is frozen, unfreeze when fine-tuning
                dh_freeze = self._backbone_frozen
            else:
                dh_freeze = bool(freeze_dense_head)
            for p in self.dense_head.parameters():
                p.requires_grad_(not dh_freeze)
            self._dense_head_frozen = dh_freeze

    def reset_ink_readout(self) -> None:
        """Re-initialize final 1x1x1 decoder ink readout (`ink_head[-1]`) for 640k branch repair."""
        last = self.ink_head[-1]
        if isinstance(last, nn.Conv3d):
            nn.init.kaiming_normal_(last.weight, mode="fan_out", nonlinearity="linear")
            if last.bias is not None:
                nn.init.constant_(last.bias, -1.5)

    def train(self, mode: bool = True) -> "DinovolInkUNet3D":
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        elif mode:
            # Keep frozen prefix blocks/stages and RoPE coordinate jitter strictly in eval mode
            # during partial fine-tuning so DropPath(0.3)/RoPE jitter never perturb frozen layers!
            rope = getattr(self.backbone, "rope_embed", None)
            if rope is not None:
                rope.eval()
            for blk in getattr(self.backbone, "blocks", []):
                params = list(blk.parameters())
                if params and not any(p.requires_grad for p in params):
                    blk.eval()
            dp = getattr(self.backbone, "down_projection", None)
            if dp is not None:
                dp_params = list(dp.parameters())
                if dp_params and not any(p.requires_grad for p in dp_params):
                    dp.eval()
                elif hasattr(dp, "stages"):
                    for st in dp.stages:
                        st_params = list(st.parameters())
                        if st_params and not any(p.requires_grad for p in st_params):
                            st.eval()
        if self.dense_head is not None and self._dense_head_frozen:
            self.dense_head.eval()
        return self

    def _run_block(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.config.grad_checkpoint and self.training and torch.is_grad_enabled():
            return grad_ckpt(mod, x, use_reentrant=False)
        return mod(x)

    def forward(self, x: torch.Tensor, *, return_diagnostics: bool = False) -> dict[str, torch.Tensor]:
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
        s0 = s1 = s2 = s3 = None
        if skips is not None:
            if len(skips) == 4:
                s0, s1, s2, s3 = skips
            elif len(skips) == 3:
                s0, s1, s2 = skips

        # Pretrained PointDenseHead dense evaluation at /2 resolution
        dh_feat_c1: torch.Tensor | None = None
        dh_shortcut_logits: torch.Tensor | None = None
        if self.dense_head is not None and skips is not None:
            half_shape = (D // 2, H // 2, W // 2)
            if self._dense_head_frozen and self._backbone_frozen:
                with torch.no_grad():
                    dh_out = self.dense_head.forward_dense_grid(
                        token_grid, skips, half_shape, z_chunk=self.config.dense_head_z_chunk
                    )
            else:
                dh_out = self.dense_head.forward_dense_grid(
                    token_grid, skips, half_shape, z_chunk=self.config.dense_head_z_chunk
                )
            assert self.dh_trunk_proj is not None and self.dh_fuse is not None and self.dh_ink_shortcut is not None
            trunk_p = self.dh_trunk_proj(dh_out["trunk"])
            dh_core = torch.cat([dh_out["ink"], dh_out["obj"], trunk_p], dim=1)
            dh_shortcut_logits = F.interpolate(
                self.dh_ink_shortcut(dh_core),
                size=(D, H, W),
                mode="trilinear",
                align_corners=False,
            )
            dh_feat_c1 = self.dh_fuse(torch.cat([dh_core, dh_out["fpn"]], dim=1))

        local0 = self._run_block(self.local_stem, x)

        # /8 bottleneck
        if s3 is not None:
            h = self._run_block(self.bottleneck, torch.cat([token_grid, s3.to(token_grid.dtype)], dim=1))
        else:
            h = self._run_block(self.bottleneck, token_grid)

        # /8 -> /4
        h = self.up2(h)
        if s2 is not None:
            if h.shape[2:] != s2.shape[2:]:
                h = F.interpolate(h, size=s2.shape[2:], mode="trilinear", align_corners=False)
            h = self._run_block(self.dec2, torch.cat([h, s2.to(h.dtype)], dim=1))
        else:
            h = self._run_block(self.dec2, h)

        # /4 -> /2
        h = self.up1(h)
        c1_parts = [h]
        if s1 is not None:
            if h.shape[2:] != s1.shape[2:]:
                h = F.interpolate(h, size=s1.shape[2:], mode="trilinear", align_corners=False)
                c1_parts[0] = h
            c1_parts.append(s1.to(h.dtype))
        if dh_feat_c1 is not None:
            if dh_feat_c1.shape[2:] != h.shape[2:]:
                dh_feat_c1 = F.interpolate(dh_feat_c1, size=h.shape[2:], mode="trilinear", align_corners=False)
            c1_parts.append(dh_feat_c1.to(h.dtype))
        h = self._run_block(self.dec1, torch.cat(c1_parts, dim=1))

        # /2 -> /1
        h = self.up0(h)
        if h.shape[2:] != local0.shape[2:]:
            h = F.interpolate(h, size=local0.shape[2:], mode="trilinear", align_corners=False)
        c0_parts = [h]
        if s0 is not None:
            if s0.shape[2:] != h.shape[2:]:
                s0 = F.interpolate(s0, size=h.shape[2:], mode="trilinear", align_corners=False)
            c0_parts.append(s0.to(h.dtype))
        c0_parts.append(local0.to(h.dtype))
        h = self._run_block(self.dec0, torch.cat(c0_parts, dim=1))

        decoder_logits = self.ink_head(h)
        if dh_shortcut_logits is not None:
            ink_logits = decoder_logits + dh_shortcut_logits.to(decoder_logits.dtype)
        else:
            ink_logits = decoder_logits

        out: dict[str, torch.Tensor] = {"ink_logits": ink_logits}
        if self.surface_head is not None:
            out["surface_logits"] = self.surface_head(h)
        if return_diagnostics:
            out["decoder_logits"] = decoder_logits
            if dh_shortcut_logits is not None:
                out["shortcut_logits"] = dh_shortcut_logits.to(decoder_logits.dtype)
        return out
