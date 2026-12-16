"""Pure-PyTorch implementation of DINOVOL's pretrained `PointDenseHead` with dense 3D grid evaluation.

Matches upstream `ScrollPrize/villa/dinovol/dinovol_2/model/model.py::PointDenseHead` key-for-key
so official whitelisted checkpoints (`dinovol_8um_ps192_102126/teacher_step_640000.pt` and
`dinovol_ps8_9.6um_101626/teacher_305k.pt`) load strictly (`missing=[], unexpected=[]`), exposing:
  - `ink` (32-d): pretrained cross-scroll semantic ink subspace
  - `obj` (64-d): pretrained papyrus sheet/fiber instance subspace (anti-bleeding prior!)
  - `trunk` (256-d or 384-d): shared multi-scale 3D FPN + CNN skip + ViT token representation
  - `fpn` (64-d): pretrained top-down 3D FPN spatial grid
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


class PointDenseHead(nn.Module):
    """Pretrained DINOVOL multi-scale 3D FPN + factored (`obj_proj`, `ink_proj`) dense head."""

    def __init__(
        self,
        token_dim: int,
        skip_channels: Sequence[int],
        hidden_dim: int = 256,
        out_dim: int = 64,
        ink_dim: int = 32,
        fpn_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.skip_channels = tuple(int(c) for c in skip_channels)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.ink_dim = int(ink_dim)
        self.fpn_dim = int(fpn_dim) if fpn_dim is not None else max(16, min(64, self.hidden_dim // 4))

        fpn_skips = self.skip_channels[2:] if len(self.skip_channels) > 2 else self.skip_channels[1:]
        if not fpn_skips:
            fpn_skips = self.skip_channels
        self._fpn_skip_start = max(0, len(self.skip_channels) - len(fpn_skips))

        self.fpn_in = nn.Conv3d(self.token_dim, self.fpn_dim, kernel_size=1)
        self.fpn_laterals = nn.ModuleList(
            nn.Conv3d(ch, self.fpn_dim, kernel_size=1) for ch in reversed(fpn_skips)
        )
        self.fpn_refines = nn.ModuleList(
            nn.Sequential(
                nn.Conv3d(self.fpn_dim, self.fpn_dim, kernel_size=3, padding=1, groups=max(1, self.fpn_dim // 8)),
                nn.GELU(),
                nn.Conv3d(self.fpn_dim, self.fpn_dim, kernel_size=1),
            )
            for _ in fpn_skips
        )
        self.fpn_norm = nn.LayerNorm(self.fpn_dim)
        self.skip_norms = nn.ModuleList(nn.LayerNorm(ch) for ch in self.skip_channels)

        in_features = self.token_dim + sum(self.skip_channels) + self.fpn_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_features, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.token_shortcut = nn.Linear(self.token_dim, self.hidden_dim)
        self.trunk_norm = nn.LayerNorm(self.hidden_dim)

        self.obj_proj = nn.Linear(self.hidden_dim, self.out_dim)
        self.ink_proj = nn.Linear(self.hidden_dim, self.ink_dim)

    def config_dict(self) -> dict[str, Any]:
        return {
            "token_dim": self.token_dim,
            "skip_channels": list(self.skip_channels),
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "ink_dim": self.ink_dim,
            "fpn_dim": self.fpn_dim,
        }

    @classmethod
    def from_config_dict(cls, d: Mapping[str, Any]) -> "PointDenseHead":
        return cls(
            token_dim=int(d["token_dim"]),
            skip_channels=tuple(int(c) for c in d["skip_channels"]),
            hidden_dim=int(d.get("hidden_dim", 256)),
            out_dim=int(d.get("out_dim", 64)),
            ink_dim=int(d.get("ink_dim", 32)),
            fpn_dim=d.get("fpn_dim"),
        )

    def compute_fpn_grid(
        self,
        token_grid_bchw: torch.Tensor,
        skips: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Run pretrained top-down 3D FPN over token grid + coarser CNN skips."""
        dtype = token_grid_bchw.dtype
        coarser_skips = skips[self._fpn_skip_start :]
        x = self.fpn_in(token_grid_bchw)
        for skip, lateral, refine in zip(reversed(coarser_skips), self.fpn_laterals, self.fpn_refines):
            target_size = skip.shape[2:]
            if x.shape[2:] != target_size:
                x = F.interpolate(x, size=target_size, mode="trilinear", align_corners=False)
            x = x + lateral(skip.to(dtype))
            x = x + refine(x)
        return x

    def forward_dense_grid(
        self,
        token_grid_bchw: torch.Tensor,
        skips: Sequence[torch.Tensor],
        target_shape: tuple[int, int, int],
        *,
        z_chunk: int = 16,
    ) -> dict[str, torch.Tensor]:
        """Evaluate pretrained FPN + trunk + ink_proj + obj_proj densely on `target_shape` (e.g. D/2, H/2, W/2).

        Uses exact align_corners=False trilinear interpolation matching `sample_grid_points`,
        and chunks along Z to keep peak VRAM < 0.4 GB on 8 GB GPUs.
        """
        dtype = token_grid_bchw.dtype
        B = token_grid_bchw.shape[0]
        Dt, Ht, Wt = target_shape

        fpn_grid = self.compute_fpn_grid(token_grid_bchw, skips)

        tok_rs = (
            token_grid_bchw
            if token_grid_bchw.shape[2:] == target_shape
            else F.interpolate(token_grid_bchw, size=target_shape, mode="trilinear", align_corners=False)
        )
        fpn_rs = (
            fpn_grid
            if fpn_grid.shape[2:] == target_shape
            else F.interpolate(fpn_grid, size=target_shape, mode="trilinear", align_corners=False)
        )
        skips_rs = [
            s.to(dtype)
            if s.shape[2:] == target_shape
            else F.interpolate(s.to(dtype), size=target_shape, mode="trilinear", align_corners=False)
            for s in skips
        ]

        ink_chunks: list[torch.Tensor] = []
        obj_chunks: list[torch.Tensor] = []
        trunk_chunks: list[torch.Tensor] = []

        def _eval_chunk(
            t_in: torch.Tensor,
            f_in: torch.Tensor,
            *s_ins: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            t_c = t_in.permute(0, 2, 3, 4, 1)
            f_c = self.fpn_norm(f_in.permute(0, 2, 3, 4, 1))
            s_c = [norm(sr.permute(0, 2, 3, 4, 1)) for norm, sr in zip(self.skip_norms, s_ins)]
            fused = torch.cat([t_c, *s_c, f_c], dim=-1)
            trunk = self.trunk_norm(self.mlp(fused) + self.token_shortcut(t_c))
            ink_emb = F.normalize(self.ink_proj(trunk).float(), dim=-1).to(dtype)
            obj_emb = F.normalize(self.obj_proj(trunk).float(), dim=-1).to(dtype)
            return (
                ink_emb.permute(0, 4, 1, 2, 3),
                obj_emb.permute(0, 4, 1, 2, 3),
                trunk.permute(0, 4, 1, 2, 3),
            )

        inputs_need_grad = token_grid_bchw.requires_grad or any(s.requires_grad for s in skips)
        params_need_grad = any(p.requires_grad for p in self.parameters())
        use_ckpt = torch.is_grad_enabled() and ((self.training and params_need_grad) or inputs_need_grad)
        for z0 in range(0, Dt, z_chunk):
            z1 = min(Dt, z0 + z_chunk)
            t_sl = tok_rs[:, :, z0:z1]
            f_sl = fpn_rs[:, :, z0:z1]
            s_sls = [sr[:, :, z0:z1] for sr in skips_rs]
            if use_ckpt:
                ink_c, obj_c, tr_c = grad_ckpt(_eval_chunk, t_sl, f_sl, *s_sls, use_reentrant=False)
            else:
                ink_c, obj_c, tr_c = _eval_chunk(t_sl, f_sl, *s_sls)
            ink_chunks.append(ink_c)
            obj_chunks.append(obj_c)
            trunk_chunks.append(tr_c)

        return {
            "ink": torch.cat(ink_chunks, dim=2),        # (B, ink_dim, Dt, Ht, Wt)
            "obj": torch.cat(obj_chunks, dim=2),        # (B, out_dim, Dt, Ht, Wt)
            "trunk": torch.cat(trunk_chunks, dim=2),    # (B, hidden_dim, Dt, Ht, Wt)
            "fpn": fpn_rs,                              # (B, fpn_dim, Dt, Ht, Wt)
        }


def build_dense_head_from_checkpoint(
    ckpt: Mapping[str, Any],
    *,
    token_dim: int,
    skip_channels: Sequence[int],
) -> PointDenseHead | None:
    """Extract and load pretrained `PointDenseHead` from an official DINOVOL teacher checkpoint."""
    if not skip_channels:
        return None
    dense_state: dict[str, torch.Tensor] | None = None
    for branch in ("teacher", "student", "model"):
        sub = ckpt.get(branch)
        if isinstance(sub, dict):
            extracted = {
                k[len("dense_head.") :]: v
                for k, v in sub.items()
                if k.startswith("dense_head.")
            }
            if extracted:
                dense_state = extracted
                break
    if not dense_state or "ink_proj.weight" not in dense_state or "fpn_in.weight" not in dense_state:
        return None

    out_dim, hidden_dim = (int(v) for v in dense_state["obj_proj.weight"].shape)
    ink_dim = int(dense_state["ink_proj.weight"].shape[0])
    fpn_dim = int(dense_state["fpn_in.weight"].shape[0])

    head = PointDenseHead(
        token_dim=int(token_dim),
        skip_channels=tuple(int(c) for c in skip_channels),
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        ink_dim=ink_dim,
        fpn_dim=fpn_dim,
    )
    head.load_state_dict(dense_state, strict=True)
    return head
