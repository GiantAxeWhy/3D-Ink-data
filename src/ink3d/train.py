"""Reproducible FP16/BF16 training loop supporting both Hybrid DINOVOL-3D and ResUNet3D.

Round 2 upgrades:
- Supports officially whitelisted DINOVOL 8-9.6 um pretrained 3D backbone (`--arch dinovol`)
  with two-phase fine-tuning (`--freeze-backbone` -> `--unfreeze-last-blocks N`).
- Exact crop-local normalization matching the backbone (`robust` for DINOVOL, `percentile`
  for ResUNet3D) with NaN-safe intensity augmentations.
- Masked surface supervision (`surface_mask`) preventing single-sheet cubes from falsely
  penalizing unlabeled wraps, plus explicit exterior air negative supervision (`air_neg_mask`).
- True cross-scroll evaluation every epoch: ROC-AUC, PR-AUC, optimal-threshold F1,
  3D recto surface Dice, and off-sheet bleed probability; saves `best.pt` by `val_roc_auc`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler

from ink3d.compliance import audit_ledger_file, validate_crop_physical_size
from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.losses import Ink3DMultiTaskLoss
from ink3d.models.dinovol_unet3d import DinovolInkConfig, DinovolInkUNet3D
from ink3d.models.resunet3d import InkSurfaceResUNet3D, ModelConfig
from ink3d.zarr_io import normalize_crop_percentile


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC matching scikit-learn (groups identical score ties)."""
    if y_true.size == 0:
        return 0.5
    y_bin = (y_true >= 0.5).astype(np.float64, copy=False)
    pos = float(y_bin.sum())
    neg = float(y_bin.size - pos)
    if pos == 0.0 or neg == 0.0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")[::-1]
    scores_sorted = y_score[order]
    y_sorted = y_bin[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1.0 - y_sorted)
    distinct = np.flatnonzero(np.diff(scores_sorted))
    thr_idxs = np.r_[distinct, y_sorted.size - 1]
    tpr = np.r_[0.0, tps[thr_idxs] / pos]
    fpr = np.r_[0.0, fps[thr_idxs] / neg]
    return float(np.trapezoid(tpr, fpr))


def fast_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact step-function Average Precision (AP) matching sklearn.metrics.average_precision_score."""
    if y_true.size == 0:
        return 0.0
    y_bin = (y_true >= 0.5).astype(np.float64, copy=False)
    pos = float(y_bin.sum())
    if pos == 0.0:
        return 0.0
    order = np.argsort(y_score, kind="mergesort")[::-1]
    scores_sorted = y_score[order]
    y_sorted = y_bin[order]
    tps = np.cumsum(y_sorted)
    distinct = np.flatnonzero(np.diff(scores_sorted))
    thr_idxs = np.r_[distinct, y_sorted.size - 1]
    tp_d = tps[thr_idxs]
    prec = tp_d / (thr_idxs.astype(np.float64) + 1.0)
    rec = tp_d / pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def best_threshold_f1(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Exact distinct-score oracle F1 including the all-positive endpoint."""
    if y_true.size == 0:
        return 0.5, 0.0
    y_bin = (y_true >= 0.5).astype(np.float64, copy=False)
    pos = float(y_bin.sum())
    if pos == 0.0:
        return 0.5, 0.0
    order = np.argsort(y_score, kind="mergesort")[::-1]
    scores_s = y_score[order]
    y_s = y_bin[order]
    tps = np.cumsum(y_s)
    distinct = np.flatnonzero(np.diff(scores_s))
    thr_idxs = np.r_[distinct, y_s.size - 1]
    tp_d = tps[thr_idxs]
    pred_pos = thr_idxs.astype(np.float64) + 1.0
    f1s = (2.0 * tp_d) / np.maximum(pred_pos + pos, 1.0)
    best_i = int(np.argmax(f1s))
    return float(scores_s[thr_idxs[best_i]]), float(f1s[best_i])


class QuotaEpochSampler(Sampler[int]):
    """Deterministic exhaustion-before-repeat domain/scroll quota sampler.

    Eliminates the ~40% unseen-shard inefficiency of `WeightedRandomSampler` by shuffling and
    exhausting each group's unique shards before repeating any shard, while honoring target
    domain quotas and an optional per-scroll-family exposure cap (e.g. `<= 0.20`).
    """

    def __init__(
        self,
        domains: list[str],
        scrolls: list[str],
        domain_weights: dict[str, float],
        *,
        num_samples: int | None = None,
        max_scroll_share: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.domains = domains
        self.scrolls = scrolls
        self.num_samples = int(num_samples or len(domains))
        self.max_scroll_share = float(max_scroll_share)
        self.base_seed = int(seed)
        self.epoch = 0

        # Group indices by domain
        self.by_domain: dict[str, list[int]] = {}
        for idx, d in enumerate(domains):
            self.by_domain.setdefault(d, []).append(idx)

        # Compute per-domain integer draw quotas summing to self.num_samples
        active_doms = sorted(self.by_domain.keys())
        raw_w = np.array([max(float(domain_weights.get(d, 1.0)), 1e-4) for d in active_doms], dtype=np.float64)
        probs = raw_w / raw_w.sum()
        quotas = np.floor(probs * self.num_samples).astype(np.int64)
        rem = self.num_samples - int(quotas.sum())
        if rem > 0:
            order = np.argsort(-(probs * self.num_samples - quotas))
            for k in order[:rem]:
                quotas[k] += 1
        self.domain_quotas: dict[str, int] = {d: int(q) for d, q in zip(active_doms, quotas)}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.base_seed, self.epoch, 7919]))
        scroll_cap = max(1, int(math.ceil(self.max_scroll_share * self.num_samples)))
        scroll_used: dict[str, int] = {}
        chosen: list[int] = []

        # Cycle through each domain's shuffled pool without replacement until its quota is filled
        for d, quota in self.domain_quotas.items():
            if quota <= 0:
                continue
            pool = list(self.by_domain[d])
            taken = 0
            # First pass(es) respecting scroll cap, fallback pass if all remaining pools hit cap
            for enforce_cap in (True, False):
                if taken >= quota:
                    break
                max_cycles = max(2, (quota // max(len(pool), 1)) + 3)
                for _ in range(max_cycles):
                    if taken >= quota:
                        break
                    rng.shuffle(pool)
                    progressed = False
                    for idx in pool:
                        if taken >= quota:
                            break
                        sc = self.scrolls[idx]
                        if enforce_cap and scroll_used.get(sc, 0) >= scroll_cap:
                            continue
                        chosen.append(idx)
                        scroll_used[sc] = scroll_used.get(sc, 0) + 1
                        taken += 1
                        progressed = True
                    if not progressed:
                        break

        rng.shuffle(chosen)
        return iter(chosen[: self.num_samples])


class ShardCubeDataset(Dataset):
    """Loads pre-built `.npz` 3D training cubes with masked surface, normal weights & UV samples."""

    def __init__(
        self,
        shard_paths: list[Path],
        *,
        crop_size: int | None = None,
        normalization_scheme: str = "robust",
        augment: bool = True,
        seed: int = 42,
        max_uv_samples: int = 0,
    ) -> None:
        self.shard_paths = shard_paths
        self.crop_size = crop_size
        self.normalization_scheme = normalization_scheme
        self.augment = augment
        self.base_seed = int(seed)
        self.max_uv_samples = int(max_uv_samples)
        self.epoch = 0
        self._draw_counts: dict[tuple[int, int], int] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._draw_counts.clear()

    def __len__(self) -> int:
        return len(self.shard_paths)

    def _item_rng(self, idx: int) -> np.random.Generator:
        wi = torch.utils.data.get_worker_info()
        worker_id = int(wi.id) if wi is not None else 0
        key = (self.epoch, int(idx))
        draw_id = self._draw_counts.get(key, 0)
        self._draw_counts[key] = draw_id + 1
        seq = np.random.SeedSequence([self.base_seed, self.epoch, worker_id, int(idx), draw_id])
        return np.random.default_rng(seq)

    def _random_subcrop(
        self, arrays: list[np.ndarray], size: int, rng: np.random.Generator
    ) -> tuple[list[np.ndarray], tuple[int, int, int]]:
        D, H, W = arrays[0].shape
        if D == size and H == size and W == size:
            return arrays, (0, 0, 0)
        if D < size or H < size or W < size:
            raise ValueError(f"Shard shape {(D, H, W)} smaller than requested crop_size={size}")
        z0 = int(rng.integers(0, D - size + 1)) if self.augment else (D - size) // 2
        y0 = int(rng.integers(0, H - size + 1)) if self.augment else (H - size) // 2
        x0 = int(rng.integers(0, W - size + 1)) if self.augment else (W - size) // 2
        return [a[z0 : z0 + size, y0 : y0 + size, x0 : x0 + size] for a in arrays], (z0, y0, x0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = self._item_rng(idx)
        with np.load(self.shard_paths[idx]) as data:
            ct_raw = data["ct"]
            ink_t = data["ink_target"].astype(np.float32) / 255.0
            ink_m = data["ink_mask"].astype(np.float32) / 255.0
            surf_t = data["surface_target"].astype(np.float32) / 255.0
            off_m = data["offsheet_neg_mask"].astype(np.float32)
            has_explicit_surf_m = "surface_mask" in data.files
            surf_m_explicit = data["surface_mask"].astype(np.float32) if has_explicit_surf_m else None
            if surf_m_explicit is not None and surf_m_explicit.max() > 1.0:
                surf_m_explicit = surf_m_explicit / 255.0
            if "ink_loss_weight" in data.files:
                ilw_raw = data["ink_loss_weight"].astype(np.float32)
                ink_lw = (ilw_raw / 255.0) if ilw_raw.max() > 1.0 else ilw_raw
            else:
                ink_lw = np.ones_like(ink_t, dtype=np.float32)
            is_curated = bool(np.asarray(data["is_curated"]).item()) if "is_curated" in data.files else False
            src_weight = float(np.asarray(data["source_weight"]).item()) if "source_weight" in data.files else 1.0
            has_uv = self.max_uv_samples > 0 and "uv_zyx" in data.files
            if has_uv:
                uv_zyx = data["uv_zyx"].astype(np.float32).copy()
                uv_nrm = data["uv_normals_zyx"].astype(np.float32).copy()
                uv_tgt = data["uv_ink_target"].astype(np.float32).copy()
                uv_tid = data["uv_tile_id"].astype(np.int32).copy()
            else:
                uv_zyx = uv_nrm = uv_tgt = uv_tid = None

        arrays = [ct_raw, ink_t, ink_m, surf_t, off_m, ink_lw]
        if surf_m_explicit is not None:
            arrays.append(surf_m_explicit)
        crop_offset = (0, 0, 0)
        if self.crop_size is not None:
            arrays, crop_offset = self._random_subcrop(arrays, self.crop_size, rng)
        if surf_m_explicit is not None:
            ct_raw, ink_t, ink_m, surf_t, off_m, ink_lw, surf_m = arrays
        else:
            ct_raw, ink_t, ink_m, surf_t, off_m, ink_lw = arrays
            if float((surf_t >= 0.5).mean()) > 0.08:
                surf_m = np.ones_like(surf_t, dtype=np.float32)
            else:
                surf_m = (ink_m > 0.05).astype(np.float32)

        S_z, S_y, S_x = ct_raw.shape
        if uv_zyx is not None:
            uv_zyx[:, 0] -= float(crop_offset[0])
            uv_zyx[:, 1] -= float(crop_offset[1])
            uv_zyx[:, 2] -= float(crop_offset[2])

        air_m = ((ct_raw <= 3) & (ink_m < 0.05) & (surf_t < 0.2)).astype(np.float32)

        if self.normalization_scheme == "percentile":
            ct_norm = normalize_crop_percentile(ct_raw)
        else:
            ct_norm = normalize_crop_for_dinovol(ct_raw, scheme=self.normalization_scheme)

        if self.augment:
            dims_sizes = (S_z, S_y, S_x)
            for axis in (0, 1, 2):
                if rng.random() < 0.5:
                    ct_norm = np.flip(ct_norm, axis=axis)
                    ink_t = np.flip(ink_t, axis=axis)
                    ink_m = np.flip(ink_m, axis=axis)
                    ink_lw = np.flip(ink_lw, axis=axis)
                    surf_t = np.flip(surf_t, axis=axis)
                    surf_m = np.flip(surf_m, axis=axis)
                    off_m = np.flip(off_m, axis=axis)
                    air_m = np.flip(air_m, axis=axis)
                    if uv_zyx is not None and uv_nrm is not None:
                        uv_zyx[:, axis] = float(dims_sizes[axis] - 1) - uv_zyx[:, axis]
                        uv_nrm[:, axis] = -uv_nrm[:, axis]

            k = int(rng.integers(0, 4))
            if k > 0 and S_z == S_y == S_x:
                plane = ((0, 1), (0, 2), (1, 2))[int(rng.integers(0, 3))]
                ct_norm = np.rot90(ct_norm, k=k, axes=plane)
                ink_t = np.rot90(ink_t, k=k, axes=plane)
                ink_m = np.rot90(ink_m, k=k, axes=plane)
                ink_lw = np.rot90(ink_lw, k=k, axes=plane)
                surf_t = np.rot90(surf_t, k=k, axes=plane)
                surf_m = np.rot90(surf_m, k=k, axes=plane)
                off_m = np.rot90(off_m, k=k, axes=plane)
                air_m = np.rot90(air_m, k=k, axes=plane)
                if uv_zyx is not None and uv_nrm is not None:
                    a, b = plane
                    S_f = float(S_z - 1)
                    for _ in range(k):
                        ca, cb = uv_zyx[:, a].copy(), uv_zyx[:, b].copy()
                        uv_zyx[:, a] = S_f - cb
                        uv_zyx[:, b] = ca
                        na, nb = uv_nrm[:, a].copy(), uv_nrm[:, b].copy()
                        uv_nrm[:, a] = -nb
                        uv_nrm[:, b] = na

            if rng.random() < 0.65:
                gain = float(rng.uniform(0.88, 1.12))
                bias = float(rng.uniform(-0.08, 0.08))
                if self.normalization_scheme == "percentile":
                    gamma = float(rng.uniform(0.85, 1.18))
                    ct_norm = np.clip((np.clip(ct_norm, 0.0, 1.0) ** gamma) * gain + bias, 0.0, 1.0)
                else:
                    ct_norm = np.clip(ct_norm * gain + bias, -10.0, 10.0).astype(np.float32)
            if rng.random() < 0.4:
                sigma = float(rng.uniform(0.01, 0.05))
                ct_norm = (ct_norm + rng.normal(0.0, sigma, size=ct_norm.shape)).astype(np.float32)
            if rng.random() < 0.30:
                w = float(rng.uniform(0.12, 0.28))
                c = 1.0 - 2.0 * w
                b = ct_norm.copy()
                b[1:-1] = c * ct_norm[1:-1] + w * (ct_norm[:-2] + ct_norm[2:])
                b2 = b.copy()
                b2[:, 1:-1] = c * b[:, 1:-1] + w * (b[:, :-2] + b[:, 2:])
                b3 = b2.copy()
                b3[:, :, 1:-1] = c * b2[:, :, 1:-1] + w * (b2[:, :, :-2] + b2[:, :, 2:])
                if rng.random() < 0.5:
                    ct_norm = b3.astype(np.float32, copy=False)
                else:
                    alpha = float(rng.uniform(0.25, 0.65))
                    ct_norm = np.clip(ct_norm + alpha * (ct_norm - b3), -10.0, 10.0).astype(np.float32)

        sample: dict[str, torch.Tensor] = {
            "ct": torch.from_numpy(np.ascontiguousarray(ct_norm)).unsqueeze(0),
            "ink_target": torch.from_numpy(np.ascontiguousarray(ink_t)).unsqueeze(0),
            "ink_mask": torch.from_numpy(np.ascontiguousarray(ink_m)).unsqueeze(0),
            "ink_loss_weight": torch.from_numpy(np.ascontiguousarray(ink_lw)).unsqueeze(0),
            "surface_target": torch.from_numpy(np.ascontiguousarray(surf_t)).unsqueeze(0),
            "surface_mask": torch.from_numpy(np.ascontiguousarray(surf_m)).unsqueeze(0),
            "offsheet_neg_mask": torch.from_numpy(np.ascontiguousarray(off_m)).unsqueeze(0),
            "air_neg_mask": torch.from_numpy(np.ascontiguousarray(air_m)).unsqueeze(0),
            "is_curated": torch.tensor(is_curated, dtype=torch.bool),
            "source_weight": torch.tensor(src_weight, dtype=torch.float32),
        }

        if self.max_uv_samples > 0:
            M = self.max_uv_samples
            out_zyx = np.zeros((M, 3), dtype=np.float32)
            out_nrm = np.zeros((M, 3), dtype=np.float32)
            out_tgt = np.zeros((M,), dtype=np.float32)
            out_tid = np.zeros((M,), dtype=np.int32)
            out_val = np.zeros((M,), dtype=np.bool_)
            if uv_zyx is not None and uv_nrm is not None and uv_tgt is not None and uv_tid is not None:
                in_b = (
                    (uv_zyx[:, 0] >= 2.0) & (uv_zyx[:, 0] <= S_z - 3.0)
                    & (uv_zyx[:, 1] >= 2.0) & (uv_zyx[:, 1] <= S_y - 3.0)
                    & (uv_zyx[:, 2] >= 2.0) & (uv_zyx[:, 2] <= S_x - 3.0)
                )
                valid_idx = np.flatnonzero(in_b)
                if valid_idx.size > M:
                    valid_idx = rng.choice(valid_idx, size=M, replace=False)
                n_k = int(valid_idx.size)
                if n_k > 0:
                    out_zyx[:n_k] = uv_zyx[valid_idx]
                    out_nrm[:n_k] = uv_nrm[valid_idx]
                    out_tgt[:n_k] = uv_tgt[valid_idx]
                    out_tid[:n_k] = uv_tid[valid_idx]
                    out_val[:n_k] = True
            sample["uv_zyx"] = torch.from_numpy(out_zyx)
            sample["uv_normals_zyx"] = torch.from_numpy(out_nrm)
            sample["uv_ink_target"] = torch.from_numpy(out_tgt)
            sample["uv_tile_id"] = torch.from_numpy(out_tid)
            sample["uv_valid"] = torch.from_numpy(out_val)

        return sample


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        if p.requires_grad:
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def split_shards_by_scroll(
    shards_dir: Path,
    val_scrolls: set[str],
    val_fraction_fallback: float = 0.15,
) -> tuple[list[Path], list[Path]]:
    all_shards = sorted(shards_dir.glob("*.npz"))
    if not all_shards:
        raise FileNotFoundError(f"No .npz shards found in {shards_dir}")

    if val_scrolls:
        val = [p for p in all_shards if any(p.name.startswith(f"{s}_") for s in val_scrolls)]
        train = [p for p in all_shards if p not in set(val)]
        if train and val:
            return train, val

    n_val = max(1, int(round(len(all_shards) * val_fraction_fallback)))
    if len(all_shards) == 1:
        return all_shards, all_shards
    return all_shards[:-n_val], all_shards[-n_val:]


def train_model(
    shards_dir: Path,
    out_dir: Path,
    *,
    ledger_path: Path | None = None,
    val_scrolls: list[str] | None = None,
    arch: str = "resunet3d",
    dinovol_ckpt: Path | None = None,
    freeze_backbone: bool = True,
    unfreeze_last_blocks: int = 0,
    unfreeze_dense_head: bool | None = None,
    backbone_lr_mult: float = 0.1,
    dense_head_lr_mult: float = 0.25,
    crop_size: int = 128,
    max_pixel_size_um: float = 9.366,
    base_channels: int = 32,
    grad_checkpoint: bool = False,
    resume_path: Path | None = None,
    epochs: int = 30,
    batch_size: int = 2,
    grad_accum: int = 4,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    ema_decay: float = 0.995,
    num_workers: int = 2,
    seed: int = 42,
    use_amp: bool = True,
    scroll_balanced: bool = False,
    domain_weights: dict[str, float] | None = None,
    max_scroll_share: float = 0.25,
    max_uv_samples: int = 0,
    save_every_epoch_ema: bool = False,
    reset_optimizer: bool = False,
    loss_kwargs: dict[str, Any] | None = None,
    device_str: str | None = None,
) -> Path:
    """Run full training loop with compliance gate, EMA, cosine LR, and cross-scroll/domain AUC selection."""
    seed_everything(seed)
    validate_crop_physical_size((crop_size, crop_size, crop_size), max_pixel_size_um)

    ledger_meta_by_stem: dict[str, dict[str, Any]] = {}
    if ledger_path is not None and ledger_path.exists():
        count, violations = audit_ledger_file(ledger_path)
        if violations:
            raise RuntimeError(f"Refusing to train — compliance audit FAILED: {violations[:3]}")
        ledger_raw = json.loads(ledger_path.read_text(encoding="utf-8"))
        for r in ledger_raw.get("regions", []):
            cid = str(r.get("cube_id") or Path(str(r.get("shard_file", ""))).stem)
            if not cid:
                raise RuntimeError(f"Ledger entry missing cube_id/shard_file in {ledger_path}")
            if cid in ledger_meta_by_stem:
                raise RuntimeError(f"Duplicate cube_id {cid!r} detected in audited ledger {ledger_path}")
            ledger_meta_by_stem[cid] = r
        print(f"Compliance pre-flight PASSED ({count} audited training cubes, 0 violations).", flush=True)

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = use_amp and device.type == "cuda"
    native_bf16 = (
        amp_enabled
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    if arch == "dinovol":
        freeze_dh = None if unfreeze_dense_head is None else (not unfreeze_dense_head)
        if resume_path is not None and resume_path.exists():
            rck = torch.load(resume_path, map_location="cpu", weights_only=False)
            dcfg = DinovolInkConfig.from_dict(rck["model_config"])
            dcfg.grad_checkpoint = grad_checkpoint
            dcfg.crop_size = (crop_size, crop_size, crop_size)
            model: torch.nn.Module = DinovolInkUNet3D(dcfg)
            model.set_backbone_trainable(
                freeze_all=freeze_backbone,
                unfreeze_last_blocks=unfreeze_last_blocks,
                freeze_dense_head=freeze_dh,
            )
            norm_scheme = dcfg.normalization_scheme
            model_cfg_dict = dcfg.to_dict()
        else:
            if dinovol_ckpt is None or not Path(dinovol_ckpt).exists():
                raise FileNotFoundError(f"--dinovol-ckpt required for --arch dinovol; got {dinovol_ckpt}")
            model = DinovolInkUNet3D.from_pretrained_dinovol(
                dinovol_ckpt,
                crop_size=(crop_size, crop_size, crop_size),
                grad_checkpoint=grad_checkpoint,
                freeze_backbone=freeze_backbone,
                unfreeze_last_blocks=unfreeze_last_blocks,
                use_dense_head=True,
                freeze_dense_head=(freeze_backbone and unfreeze_last_blocks <= 0) if freeze_dh is None else freeze_dh,
            )
            norm_scheme = model.config.normalization_scheme
            model_cfg_dict = model.config.to_dict()
    else:
        model_cfg = ModelConfig(
            base_channels=base_channels,
            predict_surface=True,
            grad_checkpoint=grad_checkpoint,
        )
        model = InkSurfaceResUNet3D(model_cfg)
        norm_scheme = "percentile"
        model_cfg_dict = model_cfg.to_dict()

    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(
        f"Arch={arch} | norm={norm_scheme} | total={total_params:.2f}M | trainable={train_params:.2f}M | "
        f"grad_ckpt={grad_checkpoint} | AMP={amp_enabled} ({amp_dtype})",
        flush=True,
    )

    train_shards, val_shards = split_shards_by_scroll(shards_dir, set(val_scrolls or []))
    if ledger_meta_by_stem:
        disk_stems = {p.stem for p in (train_shards + val_shards)}
        ledger_stems = set(ledger_meta_by_stem.keys())
        unaudited = sorted(disk_stems - ledger_stems)
        missing_on_disk = sorted(ledger_stems - disk_stems)
        if unaudited:
            raise RuntimeError(
                f"Refusing to train — {len(unaudited)} shard(s) in {shards_dir} are missing from audited "
                f"ledger {ledger_path}: {unaudited[:5]}"
            )
        if missing_on_disk:
            raise RuntimeError(
                f"Refusing to train — {len(missing_on_disk)} ledger region(s) in {ledger_path} are missing "
                f"from {shards_dir}: {missing_on_disk[:5]}"
            )
    print(f"Device={device} | train_shards={len(train_shards)} | val_shards={len(val_shards)}", flush=True)

    train_ds = ShardCubeDataset(
        train_shards, crop_size=crop_size, normalization_scheme=norm_scheme, augment=True, seed=seed, max_uv_samples=max_uv_samples
    )
    val_ds = ShardCubeDataset(
        val_shards, crop_size=crop_size, normalization_scheme=norm_scheme, augment=False, seed=seed + 1, max_uv_samples=max_uv_samples
    )

    epoch_sampler: QuotaEpochSampler | None = None
    if domain_weights and ledger_meta_by_stem and len(train_shards) > 1:
        shard_doms = [str(ledger_meta_by_stem.get(sp.stem, {}).get("domain", sp.name.split("_")[0])) for sp in train_shards]
        shard_scrolls = [str(ledger_meta_by_stem.get(sp.stem, {}).get("scroll_id", sp.name.split("_")[0])) for sp in train_shards]
        epoch_sampler = QuotaEpochSampler(
            shard_doms,
            shard_scrolls,
            domain_weights,
            num_samples=len(train_shards),
            max_scroll_share=max_scroll_share,
            seed=seed,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=epoch_sampler, num_workers=num_workers, pin_memory=(device.type == "cuda")
        )
        print(f"Using exhaustion-before-repeat QuotaEpochSampler (scroll cap={max_scroll_share:.0%}): {epoch_sampler.domain_quotas}", flush=True)
    elif scroll_balanced and len(train_shards) > 1:
        scroll_counts: dict[str, int] = {}
        for sp in train_shards:
            sc_key = sp.name.split("_")[0]
            scroll_counts[sc_key] = scroll_counts.get(sc_key, 0) + 1
        weights = [1.0 / float(scroll_counts[sp.name.split("_")[0]]) for sp in train_shards]
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(train_shards), replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=(device.type == "cuda")
        )
        print(f"Using scroll-balanced sampling across {len(scroll_counts)} scrolls: {scroll_counts}", flush=True)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda")
        )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

    criterion = Ink3DMultiTaskLoss(**(loss_kwargs or {}))

    # Differential LR for unfrozen DINOVOL backbone vs pretrained PointDenseHead vs decoder
    if arch == "dinovol":
        bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
        dh_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("dense_head.")]
        dec_params = [
            p for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("backbone.") and not n.startswith("dense_head.")
        ]
        param_groups = [{"params": dec_params, "lr": lr}]
        if dh_params:
            param_groups.append({"params": dh_params, "lr": lr * dense_head_lr_mult})
        if bb_params:
            param_groups.append({"params": bb_params, "lr": lr * backbone_lr_mult})
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]

    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    total_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup_steps = min(max(1, total_steps // 10), 150)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_auc = -1.0
    best_sharp_score = -1e9
    best_path = out_dir / "best.pt"
    best_sharp_path = out_dir / "best_sharp.pt"
    history: list[dict[str, Any]] = []
    global_step = 0
    start_epoch = 1

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if reset_optimizer and "ema_model" in ckpt:
            # Warm-start a brand-new round cleanly from the previous champion's EMA weights
            model.load_state_dict(ckpt["ema_model"])
            ema_model.load_state_dict(ckpt["ema_model"])
            print(f"Warm-started from EMA weights of {resume_path} with fresh optimizer/schedule.", flush=True)
        else:
            model.load_state_dict(ckpt["model"])
            if "ema_model" in ckpt:
                ema_model.load_state_dict(ckpt["ema_model"])
            # Load optimizer/scheduler only when param-group counts match (allows Phase 2A -> 2B unfreeze!)
            if (
                not reset_optimizer
                and "optimizer" in ckpt
                and len(ckpt["optimizer"].get("param_groups", [])) == len(optimizer.param_groups)
            ):
                try:
                    optimizer.load_state_dict(ckpt["optimizer"])
                    if "scheduler" in ckpt:
                        scheduler.load_state_dict(ckpt["scheduler"])
                    start_epoch = int(ckpt.get("epoch", 0)) + 1
                    global_step = int(ckpt.get("global_step", 0))
                except Exception as exc:
                    print(f"Starting fresh optimizer from resumed weights ({exc})", flush=True)
            else:
                print("Loaded weights from previous phase; starting fresh optimizer/schedule for new trainable groups.", flush=True)
        hist_file = out_dir / "train_history.json"
        if hist_file.exists() and start_epoch > 1:
            history = json.loads(hist_file.read_text(encoding="utf-8"))
        if start_epoch > 1:
            best_val_auc = max(
                [float(ckpt.get("val_roc_auc", -1.0))]
                + [float(h.get("val_roc_auc", -1.0)) for h in history]
            )
            best_sharp_score = max(
                [float(ckpt.get("val_sharp_score", -1e9))]
                + [float(h.get("val_sharp_score", -1e9)) for h in history]
            )
        else:
            best_val_auc = -1.0
            best_sharp_score = -1e9
        print(
            f"Resumed from {resume_path} at epoch {start_epoch} "
            f"(best_val_auc={best_val_auc:.4f}, best_sharp={best_sharp_score:.4f})",
            flush=True,
        )

    for epoch in range(start_epoch, epochs + 1):
        train_ds.set_epoch(epoch)
        if epoch_sampler is not None:
            epoch_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        n_batches = 0
        total_loader_steps = len(train_loader)
        rem_steps = total_loader_steps % grad_accum

        for step_idx, batch in enumerate(train_loader, start=1):
            ct = batch["ct"].to(device, non_blocking=True)
            ink_t = batch["ink_target"].to(device, non_blocking=True)
            ink_m = batch["ink_mask"].to(device, non_blocking=True)
            ink_lw = batch["ink_loss_weight"].to(device, non_blocking=True)
            surf_t = batch["surface_target"].to(device, non_blocking=True)
            surf_m = batch["surface_mask"].to(device, non_blocking=True)
            off_m = batch["offsheet_neg_mask"].to(device, non_blocking=True)
            air_m = batch["air_neg_mask"].to(device, non_blocking=True)
            is_cur = batch["is_curated"].to(device, non_blocking=True)
            src_w = batch["source_weight"].to(device, non_blocking=True)
            uv_batch = (
                {
                    "uv_zyx": batch["uv_zyx"].to(device, non_blocking=True),
                    "uv_normals_zyx": batch["uv_normals_zyx"].to(device, non_blocking=True),
                    "uv_ink_target": batch["uv_ink_target"].to(device, non_blocking=True),
                    "uv_tile_id": batch["uv_tile_id"].to(device, non_blocking=True),
                    "uv_valid": batch["uv_valid"].to(device, non_blocking=True),
                }
                if "uv_zyx" in batch
                else None
            )

            window_size = rem_steps if (rem_steps != 0 and step_idx > total_loader_steps - rem_steps) else grad_accum
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(ct)
                loss, _ = criterion(
                    outputs,
                    ink_t,
                    ink_m,
                    surface_target=surf_t,
                    offsheet_neg_mask=off_m,
                    surface_mask=surf_m,
                    air_neg_mask=air_m,
                    is_curated=is_cur,
                    ink_loss_weight=ink_lw,
                    source_weight=src_w,
                    uv_batch=uv_batch,
                )
                scaled_loss = loss / float(window_size)

            scaler.scale(scaled_loss).backward()
            train_loss_sum += float(loss.detach().item())
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == total_loader_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update_ema(ema_model, model, decay=min(ema_decay, 1.0 - 1.0 / (global_step + 10.0)))
                global_step += 1

        # Cross-scroll & per-domain validation using EMA weights
        ema_model.eval()
        val_loss_sum = 0.0
        all_gt: list[np.ndarray] = []
        all_pr: list[np.ndarray] = []
        by_scroll_gt: dict[str, list[np.ndarray]] = {}
        by_scroll_pr: dict[str, list[np.ndarray]] = {}
        by_domain_gt: dict[str, list[np.ndarray]] = {}
        by_domain_pr: dict[str, list[np.ndarray]] = {}
        surf_inter = 0.0
        surf_denom = 0.0
        off_sum = 0.0
        off_cnt = 0.0

        with torch.no_grad():
            for val_idx, batch in enumerate(val_loader):
                ct = batch["ct"].to(device, non_blocking=True)
                ink_t = batch["ink_target"].to(device, non_blocking=True)
                ink_m = batch["ink_mask"].to(device, non_blocking=True)
                ink_lw = batch["ink_loss_weight"].to(device, non_blocking=True)
                surf_t = batch["surface_target"].to(device, non_blocking=True)
                surf_m = batch["surface_mask"].to(device, non_blocking=True)
                off_m = batch["offsheet_neg_mask"].to(device, non_blocking=True)
                air_m = batch["air_neg_mask"].to(device, non_blocking=True)
                is_cur = batch["is_curated"].to(device, non_blocking=True)
                src_w = batch["source_weight"].to(device, non_blocking=True)
                uv_val_batch = (
                    {
                        "uv_zyx": batch["uv_zyx"].to(device, non_blocking=True),
                        "uv_normals_zyx": batch["uv_normals_zyx"].to(device, non_blocking=True),
                        "uv_ink_target": batch["uv_ink_target"].to(device, non_blocking=True),
                        "uv_tile_id": batch["uv_tile_id"].to(device, non_blocking=True),
                        "uv_valid": batch["uv_valid"].to(device, non_blocking=True),
                    }
                    if "uv_zyx" in batch
                    else None
                )

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    outputs = ema_model(ct)
                    vloss, _ = criterion(
                        outputs,
                        ink_t,
                        ink_m,
                        surface_target=surf_t,
                        offsheet_neg_mask=off_m,
                        surface_mask=surf_m,
                        air_neg_mask=air_m,
                        is_curated=is_cur,
                        ink_loss_weight=ink_lw,
                        source_weight=src_w,
                        uv_batch=uv_val_batch,
                    )
                val_loss_sum += float(vloss.item())

                ink_p = torch.sigmoid(outputs["ink_logits"]).float().squeeze().cpu().numpy()
                ink_gt = ink_t.squeeze().cpu().numpy()
                on = ink_m.squeeze().cpu().numpy() >= 0.9
                if on.any():
                    g_sub = (ink_gt[on] >= 0.5).astype(np.float32)[::4]
                    p_sub = ink_p[on][::4]
                    all_gt.append(g_sub)
                    all_pr.append(p_sub)
                    sp_val = val_shards[val_idx]
                    sc_name = sp_val.name.split("_")[0]
                    by_scroll_gt.setdefault(sc_name, []).append(g_sub)
                    by_scroll_pr.setdefault(sc_name, []).append(p_sub)
                    dom_name = str(ledger_meta_by_stem.get(sp_val.stem, {}).get("domain", ""))
                    if dom_name:
                        by_domain_gt.setdefault(dom_name, []).append(g_sub)
                        by_domain_pr.setdefault(dom_name, []).append(p_sub)

                off = off_m.squeeze().cpu().numpy() > 0.5
                if off.any():
                    off_sum += float(ink_p[off].sum())
                    off_cnt += float(off.sum())

                if "surface_logits" in outputs:
                    sp = torch.sigmoid(outputs["surface_logits"]).float().squeeze().cpu().numpy() >= 0.5
                    sg = surf_t.squeeze().cpu().numpy() >= 0.5
                    sm = surf_m.squeeze().cpu().numpy() > 0.5
                    surf_inter += float((sp & sg & sm).sum())
                    surf_denom += float((sp & sm).sum() + (sg & sm).sum())

        y_true = np.concatenate(all_gt) if all_gt else np.zeros((0,), dtype=np.float32)
        y_score = np.concatenate(all_pr) if all_pr else np.zeros((0,), dtype=np.float32)
        pooled_auc = fast_roc_auc(y_true, y_score)
        val_ap = fast_pr_auc(y_true, y_score)
        val_thr, val_f1 = best_threshold_f1(y_true, y_score)
        val_surf_dice = (2.0 * surf_inter) / max(surf_denom, 1.0)
        val_off_bleed = off_sum / max(off_cnt, 1.0)

        per_scroll_auc: dict[str, float] = {}
        for sc_name in sorted(by_scroll_gt.keys()):
            per_scroll_auc[sc_name] = round(
                fast_roc_auc(np.concatenate(by_scroll_gt[sc_name]), np.concatenate(by_scroll_pr[sc_name])), 4
            )
        per_domain_auc: dict[str, float] = {}
        for dom_name in sorted(by_domain_gt.keys()):
            per_domain_auc[dom_name] = round(
                fast_roc_auc(np.concatenate(by_domain_gt[dom_name]), np.concatenate(by_domain_pr[dom_name])), 4
            )
        # Prefer per-domain macro AUC when multiple held-out domains exist (native 8.64/9.36 + curated L2),
        # else scroll-balanced macro AUC.
        if len(per_domain_auc) > 1:
            val_auc = float(np.mean(list(per_domain_auc.values())))
        elif len(per_scroll_auc) > 1:
            val_auc = float(np.mean(list(per_scroll_auc.values())))
        else:
            val_auc = pooled_auc

        avg_train = train_loss_sum / max(1, n_batches)
        avg_val = val_loss_sum / max(1, len(val_loader))
        cur_lr = scheduler.get_last_lr()[0]

        sharp_score = float(val_auc + 0.15 * val_surf_dice - 0.10 * val_off_bleed)

        rec = {
            "epoch": epoch,
            "train_loss": round(avg_train, 5),
            "val_loss": round(avg_val, 5),
            "val_roc_auc": round(val_auc, 5),
            "val_pooled_auc": round(pooled_auc, 5),
            "val_per_scroll_auc": per_scroll_auc,
            "val_per_domain_auc": per_domain_auc,
            "val_pr_auc": round(val_ap, 5),
            "val_best_f1": round(val_f1, 5),
            "val_best_thr": round(val_thr, 2),
            "val_surf_dice": round(val_surf_dice, 5),
            "val_off_bleed": round(val_off_bleed, 5),
            "val_sharp_score": round(sharp_score, 5),
            "lr": cur_lr,
        }
        history.append(rec)
        sc_str = " ".join(f"{k}={v:.4f}" for k, v in (per_domain_auc or per_scroll_auc).items())
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | train={avg_train:.4f} | val={avg_val:.4f} | "
            f"AUC={val_auc:.4f} ({sc_str}) | AP={val_ap:.4f} | F1={val_f1:.4f}@{val_thr:.2f} | "
            f"surfDice={val_surf_dice:.4f} | bleed={val_off_bleed:.3f} | sharp={sharp_score:.4f} | lr={cur_lr:.2e}",
            flush=True,
        )

        ckpt_payload = {
            "arch": arch,
            "normalization_scheme": norm_scheme,
            "epoch": epoch,
            "global_step": global_step,
            "seed": seed,
            "crop_size": crop_size,
            "model_config": model_cfg_dict,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "val_roc_auc": val_auc,
            "val_pr_auc": val_ap,
            "val_best_f1": val_f1,
            "val_best_thr": val_thr,
            "val_surf_dice": val_surf_dice,
            "val_off_bleed": val_off_bleed,
            "val_sharp_score": sharp_score,
        }
        def _atomic_save(payload: dict[str, Any], target_p: Path) -> None:
            tmp_p = target_p.with_suffix(".pt.tmp")
            torch.save(payload, tmp_p)
            tmp_p.replace(target_p)

        _atomic_save(ckpt_payload, out_dir / "latest.pt")
        (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if save_every_epoch_ema:
            ema_only = {k: v for k, v in ckpt_payload.items() if k not in ("optimizer", "scheduler", "model")}
            ema_only["model"] = ema_only["ema_model"]
            _atomic_save(ema_only, out_dir / f"ema_ep{epoch:02d}.pt")
        if val_auc >= best_val_auc:
            best_val_auc = val_auc
            _atomic_save(ckpt_payload, best_path)
        if sharp_score >= best_sharp_score:
            best_sharp_score = sharp_score
            _atomic_save(ckpt_payload, best_sharp_path)

    print(
        f"Training complete. Best EMA val_roc_auc={best_val_auc:.4f} ({best_path}) | "
        f"Best sharp_score={best_sharp_score:.4f} ({best_sharp_path})",
        flush=True,
    )
    return best_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train rule-compliant 3D volumetric ink detector")
    ap.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/dinovol_ink3d_v2"))
    ap.add_argument("--ledger", type=Path, default=Path("manifests/training_regions_used.json"))
    ap.add_argument("--val-scrolls", nargs="*", default=["PHerc0814"], help="Hold-out scroll(s) for cross-scroll validation")
    ap.add_argument("--arch", choices=["dinovol", "resunet3d"], default="dinovol")
    ap.add_argument("--dinovol-ckpt", type=Path, default=None, help="Path to whitelisted DINOVOL teacher `.pt`")
    ap.add_argument("--freeze-backbone", action="store_true", help="Freeze DINOVOL backbone (Phase 2A)")
    ap.add_argument("--unfreeze-last-blocks", type=int, default=0, help="Unfreeze last N DINOVOL blocks (Phase 2B)")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1, help="LR multiplier for unfrozen DINOVOL blocks")
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--base-channels", type=int, default=32)
    ap.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing for 8 GB GPUs")
    ap.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path to resume or fine-tune from")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scroll-balanced", action="store_true", help="Balance sampling equally across training scrolls")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args(argv)

    train_model(
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        ledger_path=args.ledger,
        val_scrolls=args.val_scrolls,
        arch=args.arch,
        dinovol_ckpt=args.dinovol_ckpt,
        freeze_backbone=args.freeze_backbone,
        unfreeze_last_blocks=args.unfreeze_last_blocks,
        backbone_lr_mult=args.backbone_lr_mult,
        crop_size=args.crop_size,
        base_channels=args.base_channels,
        grad_checkpoint=args.grad_checkpoint,
        resume_path=args.resume,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        num_workers=args.num_workers,
        seed=args.seed,
        use_amp=not args.no_amp,
        scroll_balanced=args.scroll_balanced,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
