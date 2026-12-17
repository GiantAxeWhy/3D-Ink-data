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

from ink3d.augment_ct3d import CT3DPhysicsAugConfig, apply_ct3d_physics_aug
from ink3d.compliance import audit_ledger_file, validate_crop_physical_size
from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.losses import (
    LABEL_KIND_CURATED,
    LABEL_KIND_DUAL_READER,
    LABEL_KIND_SINGLE_TEACHER,
    LABEL_KIND_STR_TO_ID,
    Ink3DMultiTaskLoss,
)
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


SCROLL_FAMILY_MAP: dict[str, str] = {
    "PHerc0343": "PHerc0343_family",
    "PHerc0343P": "PHerc0343_family",
    "PHerc0175A": "PHerc0175_family",
    "PHerc0175B": "PHerc0175_family",
    "PHerc0483A": "PHerc0483_family",
    "PHerc0483B": "PHerc0483_family",
    "PHerc0490A": "PHerc0490_family",
    "PHerc0490B": "PHerc0490_family",
    "PHerc0846A": "PHerc0846_family",
    "PHerc0846B": "PHerc0846_family",
}


def canonical_scroll_family(scroll_id: str) -> str:
    """Group sibling scroll scans (e.g., PHerc0343 & PHerc0343P, A/B pairs) into one cap family."""
    return SCROLL_FAMILY_MAP.get(str(scroll_id), str(scroll_id))


class QuotaEpochSampler(Sampler[int]):
    """Deterministic exhaustion-before-repeat domain/scroll-family quota sampler.

    Round 9 P0 upgrade:
    - Groups sibling scrolls into canonical families (`PHerc0343` + `PHerc0343P` -> `PHerc0343_family`).
    - Strictly enforces per-family exposure cap (`strict_cap=True`) and per-cube repeat cap
      (`max_repeats_per_item=2`) instead of silently dropping caps when a constrained domain runs out!
    - Allocates most-constrained domains first (fewest scroll families), exhausts unique unseen cubes
      before ANY repeat, redistributes any cap-blocked overflow to eligible under-cap pools, and logs
      exact per-epoch exposure & unique coverage statistics in `self.last_epoch_stats`.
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
        strict_cap: bool = True,
        max_repeats_per_item: int = 2,
        segments: list[str] | None = None,
        max_segment_share: float = 1.0,
        group_scroll_families: bool = True,
    ) -> None:
        self.domains = list(domains)
        self.scrolls = list(scrolls)
        self.families = [
            canonical_scroll_family(s) if group_scroll_families else str(s)
            for s in self.scrolls
        ]
        self.segments = list(segments) if segments is not None else None
        self.num_samples = int(num_samples or len(domains))
        self.max_scroll_share = float(max_scroll_share)
        self.max_segment_share = float(max_segment_share)
        self.strict_cap = bool(strict_cap)
        self.max_repeats_per_item = max(1, int(max_repeats_per_item))
        self.base_seed = int(seed)
        self.epoch = 0
        self.last_epoch_stats: dict[str, Any] = {}

        # Group indices by domain
        self.by_domain: dict[str, list[int]] = {}
        self.domain_families: dict[str, set[str]] = {}
        for idx, d in enumerate(self.domains):
            self.by_domain.setdefault(d, []).append(idx)
            self.domain_families.setdefault(d, set()).add(self.families[idx])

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
        uniq_fams = sorted(set(self.families))
        raw_fam_cap = max(1, int(math.floor(self.max_scroll_share * self.num_samples + 1e-9)))
        # Ensure cap is mathematically feasible given distinct family count
        min_feasible_cap = int(math.ceil(self.num_samples / max(1, len(uniq_fams))))
        fam_cap = max(raw_fam_cap, min_feasible_cap)

        seg_cap = (
            max(1, int(math.ceil(self.max_segment_share * self.num_samples)))
            if (self.segments is not None and self.max_segment_share < 0.999)
            else self.num_samples
        )

        # Effective per-item repeat limit (bump only if total feasible pool < num_samples)
        fam_pool_sizes: dict[str, int] = {}
        for fam in self.families:
            fam_pool_sizes[fam] = fam_pool_sizes.get(fam, 0) + 1
        eff_max_rep = self.max_repeats_per_item
        while sum(min(fam_cap, sz * eff_max_rep) for sz in fam_pool_sizes.values()) < self.num_samples:
            eff_max_rep += 1
            if eff_max_rep > self.num_samples:
                break

        fam_used: dict[str, int] = {}
        seg_used: dict[str, int] = {}
        item_used: dict[int, int] = {}
        dom_taken: dict[str, int] = {d: 0 for d in self.domain_quotas}
        chosen: list[int] = []

        # Allocate most-constrained domains first (fewest distinct scroll families) so shared
        # families like PHerc0139 are not completely consumed by multi-scroll L2 before native curated!
        dom_order = sorted(
            self.domain_quotas.keys(),
            key=lambda d: (len(self.domain_families[d]), len(self.by_domain[d]), d),
        )

        def _can_take(idx: int, rep_limit: int, check_fam: bool, check_seg: bool) -> bool:
            if item_used.get(idx, 0) >= rep_limit:
                return False
            if check_fam and fam_used.get(self.families[idx], 0) >= fam_cap:
                return False
            if check_seg and self.segments is not None and seg_used.get(self.segments[idx], 0) >= seg_cap:
                return False
            return True

        def _take(idx: int, d: str) -> None:
            chosen.append(idx)
            item_used[idx] = item_used.get(idx, 0) + 1
            fam = self.families[idx]
            fam_used[fam] = fam_used.get(fam, 0) + 1
            if self.segments is not None:
                sg = self.segments[idx]
                seg_used[sg] = seg_used.get(sg, 0) + 1
            dom_taken[d] = dom_taken.get(d, 0) + 1

        def _interleaved_domain_pool(d: str) -> list[int]:
            """Shuffle within each scroll family and interleave round-robin so small scrolls aren't starved."""
            by_f: dict[str, list[int]] = {}
            for idx in self.by_domain[d]:
                by_f.setdefault(self.families[idx], []).append(idx)
            fkeys = list(by_f.keys())
            rng.shuffle(fkeys)
            for fk in fkeys:
                rng.shuffle(by_f[fk])
            out: list[int] = []
            pos = 0
            while True:
                added = False
                for fk in fkeys:
                    lst = by_f[fk]
                    if pos < len(lst):
                        out.append(lst[pos])
                        added = True
                if not added:
                    break
                pos += 1
            return out

        # Pass 1: Exhaust unique unseen cubes (`rep_limit = 1`) across all domains under strict caps
        for d in dom_order:
            quota = self.domain_quotas[d]
            if quota <= 0:
                continue
            for idx in _interleaved_domain_pool(d):
                if dom_taken[d] >= quota:
                    break
                if _can_take(idx, rep_limit=1, check_fam=True, check_seg=True):
                    _take(idx, d)

        # Pass 2: Fill remaining domain quotas with bounded repeats (`rep_limit = 2..eff_max_rep`) under strict fam cap
        for rep_lim in range(2, eff_max_rep + 1):
            for d in dom_order:
                quota = self.domain_quotas[d]
                if dom_taken[d] >= quota:
                    continue
                for idx in _interleaved_domain_pool(d):
                    if dom_taken[d] >= quota:
                        break
                    if _can_take(idx, rep_limit=rep_lim, check_fam=True, check_seg=True):
                        _take(idx, d)

        # Pass 3: Redistribute any cap-blocked domain deficit across OTHER under-cap pools
        # (NEVER silently drops family cap when strict_cap=True! Exhausts unseen items first.)
        if len(chosen) < self.num_samples:
            all_idxs = list(range(len(self.domains)))
            for check_seg in (True, False):
                for rep_lim in range(1, eff_max_rep + 1):
                    if len(chosen) >= self.num_samples:
                        break
                    rng.shuffle(all_idxs)
                    for idx in all_idxs:
                        if len(chosen) >= self.num_samples:
                            break
                        if _can_take(idx, rep_limit=rep_lim, check_fam=True, check_seg=check_seg):
                            _take(idx, self.domains[idx])

        # Only if strict_cap=False (legacy opt-out) allow exceeding fam_cap to reach num_samples
        if not self.strict_cap and len(chosen) < self.num_samples:
            all_idxs = list(range(len(self.domains)))
            while len(chosen) < self.num_samples:
                rng.shuffle(all_idxs)
                for idx in all_idxs:
                    if len(chosen) >= self.num_samples:
                        break
                    _take(idx, self.domains[idx])

        rng.shuffle(chosen)
        n_total = max(1, len(chosen))
        n_unique = len(set(chosen))
        self.last_epoch_stats = {
            "epoch": self.epoch,
            "total_draws": len(chosen),
            "unique_cubes": n_unique,
            "unique_coverage": round(n_unique / float(n_total), 4),
            "max_item_repeats": max(item_used.values()) if item_used else 0,
            "family_cap": fam_cap,
            "family_counts": dict(sorted(fam_used.items())),
            "family_shares": {k: round(v / float(n_total), 4) for k, v in sorted(fam_used.items())},
            "domain_counts": dict(sorted(dom_taken.items())),
        }
        return iter(chosen[: self.num_samples])


class ShardCubeDataset(Dataset):
    """Loads pre-built `.npz` 3D training cubes with masked surface, normal weights, M7 flags & UV samples."""

    def __init__(
        self,
        shard_paths: list[Path],
        *,
        crop_size: int | None = None,
        normalization_scheme: str = "robust",
        augment: bool = True,
        seed: int = 42,
        max_uv_samples: int = 0,
        max_uv_bce_samples: int = 0,
        max_uv_rank_samples: int = 0,
        physics_aug_cfg: CT3DPhysicsAugConfig | None = None,
        strict_m7_flag: bool = False,
    ) -> None:
        self.shard_paths = shard_paths
        self.crop_size = crop_size
        self.normalization_scheme = normalization_scheme
        self.augment = augment
        self.base_seed = int(seed)
        self.max_uv_samples = int(max_uv_samples)
        self.max_uv_bce_samples = int(max_uv_bce_samples)
        self.max_uv_rank_samples = int(max_uv_rank_samples)
        self.physics_aug_cfg = physics_aug_cfg
        self.strict_m7_flag = bool(strict_m7_flag)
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

    @staticmethod
    def _load_uv_group(data: Any, prefix: str) -> dict[str, np.ndarray] | None:
        zk = f"{prefix}zyx"
        if zk not in data.files:
            return None
        grp: dict[str, np.ndarray] = {
            "zyx": data[zk].astype(np.float32).copy(),
            "nrm": data[f"{prefix}normals_zyx"].astype(np.float32).copy(),
            "tgt": data[f"{prefix}ink_target"].astype(np.float32).copy(),
            "tid": data[f"{prefix}tile_id"].astype(np.int32).copy(),
        }
        dk = f"{prefix}disagree"
        if dk in data.files:
            grp["dis"] = data[dk].astype(np.float32).copy()
        return grp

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
            if "reader_disagreement" in data.files:
                rd_raw = data["reader_disagreement"].astype(np.float32)
                disagree_vol = (rd_raw / 255.0) if rd_raw.max() > 1.0 else rd_raw
            else:
                disagree_vol = np.zeros_like(ink_t, dtype=np.float32)

            is_curated = bool(np.asarray(data["is_curated"]).item()) if "is_curated" in data.files else False
            src_weight = float(np.asarray(data["source_weight"]).item()) if "source_weight" in data.files else 1.0
            if "has_valid_m7" in data.files:
                has_valid_m7 = bool(np.asarray(data["has_valid_m7"]).item())
            else:
                has_valid_m7 = not self.strict_m7_flag
            if "label_kind_id" in data.files:
                label_kind_id = int(np.asarray(data["label_kind_id"]).item())
            else:
                label_kind_id = LABEL_KIND_CURATED if is_curated else LABEL_KIND_DUAL_READER

            uv_groups: dict[str, dict[str, np.ndarray] | None] = {}
            if self.max_uv_samples > 0:
                uv_groups["uv_"] = self._load_uv_group(data, "uv_")
            if self.max_uv_bce_samples > 0:
                uv_groups["uv_bce_"] = self._load_uv_group(data, "uv_bce_") or self._load_uv_group(data, "uv_")
            if self.max_uv_rank_samples > 0:
                uv_groups["uv_rank_"] = self._load_uv_group(data, "uv_rank_") or self._load_uv_group(data, "uv_")

        arrays = [ct_raw, ink_t, ink_m, surf_t, off_m, ink_lw, disagree_vol]
        if surf_m_explicit is not None:
            arrays.append(surf_m_explicit)
        crop_offset = (0, 0, 0)
        if self.crop_size is not None:
            arrays, crop_offset = self._random_subcrop(arrays, self.crop_size, rng)
        if surf_m_explicit is not None:
            ct_raw, ink_t, ink_m, surf_t, off_m, ink_lw, disagree_vol, surf_m = arrays
        else:
            ct_raw, ink_t, ink_m, surf_t, off_m, ink_lw, disagree_vol = arrays
            if float((surf_t >= 0.5).mean()) > 0.08:
                surf_m = np.ones_like(surf_t, dtype=np.float32)
            else:
                surf_m = (ink_m > 0.05).astype(np.float32)

        S_z, S_y, S_x = ct_raw.shape
        for grp in uv_groups.values():
            if grp is not None:
                grp["zyx"][:, 0] -= float(crop_offset[0])
                grp["zyx"][:, 1] -= float(crop_offset[1])
                grp["zyx"][:, 2] -= float(crop_offset[2])

        # Compute exterior air mask strictly from RAW unperturbed CT before any intensity/physics aug!
        air_m = ((ct_raw <= 3) & (ink_m < 0.05) & (surf_t < 0.2)).astype(np.float32)

        use_physics_aug = bool(self.augment and self.physics_aug_cfg is not None and self.physics_aug_cfg.enabled)
        if use_physics_aug:
            assert self.physics_aug_cfg is not None
            ct_norm, _ = apply_ct3d_physics_aug(ct_raw, self.normalization_scheme, self.physics_aug_cfg, rng)
        elif self.normalization_scheme == "percentile":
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
                    disagree_vol = np.flip(disagree_vol, axis=axis)
                    surf_t = np.flip(surf_t, axis=axis)
                    surf_m = np.flip(surf_m, axis=axis)
                    off_m = np.flip(off_m, axis=axis)
                    air_m = np.flip(air_m, axis=axis)
                    for grp in uv_groups.values():
                        if grp is not None:
                            grp["zyx"][:, axis] = float(dims_sizes[axis] - 1) - grp["zyx"][:, axis]
                            grp["nrm"][:, axis] = -grp["nrm"][:, axis]

            k = int(rng.integers(0, 4))
            if k > 0 and S_z == S_y == S_x:
                plane = ((0, 1), (0, 2), (1, 2))[int(rng.integers(0, 3))]
                ct_norm = np.rot90(ct_norm, k=k, axes=plane)
                ink_t = np.rot90(ink_t, k=k, axes=plane)
                ink_m = np.rot90(ink_m, k=k, axes=plane)
                ink_lw = np.rot90(ink_lw, k=k, axes=plane)
                disagree_vol = np.rot90(disagree_vol, k=k, axes=plane)
                surf_t = np.rot90(surf_t, k=k, axes=plane)
                surf_m = np.rot90(surf_m, k=k, axes=plane)
                off_m = np.rot90(off_m, k=k, axes=plane)
                air_m = np.rot90(air_m, k=k, axes=plane)
                a, b = plane
                S_f = float(S_z - 1)
                for grp in uv_groups.values():
                    if grp is not None:
                        for _ in range(k):
                            ca, cb = grp["zyx"][:, a].copy(), grp["zyx"][:, b].copy()
                            grp["zyx"][:, a] = S_f - cb
                            grp["zyx"][:, b] = ca
                            na, nb = grp["nrm"][:, a].copy(), grp["nrm"][:, b].copy()
                            grp["nrm"][:, a] = -nb
                            grp["nrm"][:, b] = na

            if not use_physics_aug:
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
            "reader_disagreement": torch.from_numpy(np.ascontiguousarray(disagree_vol)).unsqueeze(0),
            "surface_target": torch.from_numpy(np.ascontiguousarray(surf_t)).unsqueeze(0),
            "surface_mask": torch.from_numpy(np.ascontiguousarray(surf_m)).unsqueeze(0),
            "offsheet_neg_mask": torch.from_numpy(np.ascontiguousarray(off_m)).unsqueeze(0),
            "air_neg_mask": torch.from_numpy(np.ascontiguousarray(air_m)).unsqueeze(0),
            "is_curated": torch.tensor(is_curated, dtype=torch.bool),
            "source_weight": torch.tensor(src_weight, dtype=torch.float32),
            "has_valid_m7": torch.tensor(has_valid_m7, dtype=torch.bool),
            "label_kind": torch.tensor(label_kind_id, dtype=torch.long),
        }

        def _pack_uv_tensor(prefix: str, max_n: int, margin: float) -> None:
            grp = uv_groups.get(prefix)
            out_zyx = np.zeros((max_n, 3), dtype=np.float32)
            out_nrm = np.zeros((max_n, 3), dtype=np.float32)
            out_tgt = np.zeros((max_n,), dtype=np.float32)
            out_tid = np.zeros((max_n,), dtype=np.int32)
            out_dis = np.zeros((max_n,), dtype=np.float32)
            out_val = np.zeros((max_n,), dtype=np.bool_)
            if grp is not None and grp["zyx"].shape[0] > 0:
                zyx = grp["zyx"]
                in_b = (
                    (zyx[:, 0] >= margin) & (zyx[:, 0] <= float(S_z) - 1.0 - margin)
                    & (zyx[:, 1] >= margin) & (zyx[:, 1] <= float(S_y) - 1.0 - margin)
                    & (zyx[:, 2] >= margin) & (zyx[:, 2] <= float(S_x) - 1.0 - margin)
                )
                valid_idx = np.flatnonzero(in_b)
                if valid_idx.size > max_n:
                    valid_idx = rng.choice(valid_idx, size=max_n, replace=False)
                n_k = int(valid_idx.size)
                if n_k > 0:
                    out_zyx[:n_k] = zyx[valid_idx]
                    out_nrm[:n_k] = grp["nrm"][valid_idx]
                    out_tgt[:n_k] = grp["tgt"][valid_idx]
                    out_tid[:n_k] = grp["tid"][valid_idx]
                    if "dis" in grp:
                        out_dis[:n_k] = grp["dis"][valid_idx]
                    out_val[:n_k] = True
            sample[f"{prefix}zyx"] = torch.from_numpy(out_zyx)
            sample[f"{prefix}normals_zyx"] = torch.from_numpy(out_nrm)
            sample[f"{prefix}ink_target"] = torch.from_numpy(out_tgt)
            sample[f"{prefix}tile_id"] = torch.from_numpy(out_tid)
            sample[f"{prefix}disagree"] = torch.from_numpy(out_dis)
            sample[f"{prefix}valid"] = torch.from_numpy(out_val)

        if self.max_uv_samples > 0:
            _pack_uv_tensor("uv_", self.max_uv_samples, margin=2.0)
        if self.max_uv_bce_samples > 0:
            _pack_uv_tensor("uv_bce_", self.max_uv_bce_samples, margin=2.0)
        if self.max_uv_rank_samples > 0:
            _pack_uv_tensor("uv_rank_", self.max_uv_rank_samples, margin=2.0)

        return sample


class L2SPAnchor:
    """Group-normalized L2-SP anchor regularization toward a frozen warm-start reference (`theta_0`).

    Formula: `L_SP = sum_g lambda_g * (||theta_g - theta_{0,g}||_2^2 / (||theta_{0,g}||_2^2 + 1e-8))`
    Excludes 1D bias/norm affine params and near-zero initial params (`||theta_0||^2 < 1e-8`).
    Supports exact analytic FP32 gradient application & per-group `||grad_SP|| / ||grad_task||` telemetry.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        anchor_state: dict[str, torch.Tensor],
        lambdas: dict[str, float],
        *,
        device: torch.device,
    ) -> None:
        self.lambdas = {str(k): float(v) for k, v in lambdas.items() if float(v) > 0.0}
        self.groups: dict[str, list[tuple[str, torch.nn.Parameter, torch.Tensor]]] = {}
        self.group_norm0_sq: dict[str, float] = {}

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
                continue
            if name not in anchor_state:
                continue
            ref = anchor_state[name].detach().to(device=device, dtype=torch.float32)
            if tuple(ref.shape) != tuple(param.shape):
                continue
            n0_sq = float(torch.sum(ref * ref).item())
            if n0_sq < 1e-8:
                continue
            grp = self.classify_param(name)
            if grp not in self.lambdas:
                continue
            self.groups.setdefault(grp, []).append((name, param, ref))
            self.group_norm0_sq[grp] = self.group_norm0_sq.get(grp, 0.0) + n0_sq

    @staticmethod
    def classify_param(name: str) -> str:
        if name.startswith("local_stem."):
            return "local_stem"
        if name.startswith("backbone.down_projection."):
            return "cnn"
        if name.startswith("backbone."):
            return "vit"
        if name.startswith("dense_head."):
            return "dense_head"
        return "decoder"

    @torch.no_grad()
    def compute_loss_value(self) -> float:
        total = 0.0
        for grp, items in self.groups.items():
            lam = self.lambdas[grp]
            denom = self.group_norm0_sq[grp] + 1e-8
            diff_sq = 0.0
            for _, p, ref in items:
                d = p.detach().float() - ref
                diff_sq += float(torch.sum(d * d).item())
            total += lam * (diff_sq / denom)
        return total

    @torch.no_grad()
    def apply_grad_and_measure(self) -> dict[str, float]:
        """Add exact `grad L_SP` to `param.grad` (after `scaler.unscale_`) and return grad-ratio telemetry."""
        stats: dict[str, float] = {}
        total_loss = 0.0
        for grp, items in self.groups.items():
            lam = self.lambdas[grp]
            denom = self.group_norm0_sq[grp] + 1e-8
            scale = 2.0 * lam / denom
            task_sq = 0.0
            sp_sq = 0.0
            diff_sq = 0.0
            for _, p, ref in items:
                diff = p.detach().float() - ref
                diff_sq += float(torch.sum(diff * diff).item())
                g_sp = scale * diff
                sp_sq += float(torch.sum(g_sp * g_sp).item())
                if p.grad is not None:
                    task_sq += float(torch.sum(p.grad.detach().float() ** 2).item())
                    p.grad.add_(g_sp.to(dtype=p.grad.dtype))
                else:
                    p.grad = g_sp.to(dtype=p.dtype)
            total_loss += lam * (diff_sq / denom)
            stats[f"{grp}_grad_ratio"] = round(math.sqrt(sp_sq) / (math.sqrt(task_sq) + 1e-8), 4)
        stats["l2sp_loss"] = round(total_loss, 6)
        return stats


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
    val_cube_ids: list[str] | None = None,
    exclude_train_scrolls: list[str] | None = None,
    arch: str = "resunet3d",
    dinovol_ckpt: Path | None = None,
    freeze_backbone: bool = True,
    unfreeze_last_blocks: int = 0,
    unfreeze_vit_blocks: int | None = None,
    unfreeze_cnn_stages: int | None = None,
    unfreeze_norm: bool | None = None,
    unfreeze_dense_head: bool | None = None,
    backbone_lr_mult: float = 0.1,
    dense_head_lr_mult: float = 0.25,
    reset_ink_readout: bool = False,
    return_diagnostics: bool = False,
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
    strict_scroll_cap: bool = True,
    max_repeats_per_cube: int = 2,
    max_segment_share: float = 1.0,
    max_uv_samples: int = 0,
    max_uv_bce_samples: int = 0,
    max_uv_rank_samples: int = 0,
    physics_aug_cfg: CT3DPhysicsAugConfig | None = None,
    strict_m7_flag: bool = False,
    l2sp_lambdas: dict[str, float] | None = None,
    l2sp_anchor_path: Path | None = None,
    max_optimizer_steps: int | None = None,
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
                unfreeze_vit_blocks=unfreeze_vit_blocks,
                unfreeze_cnn_stages=unfreeze_cnn_stages,
                unfreeze_norm=unfreeze_norm,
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
            if unfreeze_vit_blocks is not None or unfreeze_cnn_stages is not None or unfreeze_norm is not None:
                model.set_backbone_trainable(
                    freeze_all=freeze_backbone,
                    freeze_dense_head=freeze_dh,
                    unfreeze_vit_blocks=unfreeze_vit_blocks,
                    unfreeze_cnn_stages=unfreeze_cnn_stages,
                    unfreeze_norm=unfreeze_norm,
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

    if val_cube_ids is not None:
        all_disk = sorted(shards_dir.glob("*.npz"))
        if not all_disk:
            raise FileNotFoundError(f"No .npz shards found in {shards_dir}")
        by_stem = {p.stem: p for p in all_disk}
        missing_val = [cid for cid in val_cube_ids if cid not in by_stem]
        if missing_val:
            raise RuntimeError(f"Fixed val_cube_ids missing from {shards_dir}: {missing_val[:5]}")
        val_set = set(val_cube_ids)
        val_shards = [by_stem[cid] for cid in val_cube_ids]
        train_shards = [p for p in all_disk if p.stem not in val_set]
        if not train_shards:
            raise RuntimeError("Fixed val_cube_ids consumed all shards; zero training shards remain!")
    else:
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
    if exclude_train_scrolls:
        excl = set(exclude_train_scrolls)
        before_n = len(train_shards)
        train_shards = [
            p for p in train_shards
            if str(ledger_meta_by_stem.get(p.stem, {}).get("scroll_id", p.name.split("_")[0])) not in excl
        ]
        print(f"Excluded train scrolls {sorted(excl)}: train_shards {before_n} -> {len(train_shards)}", flush=True)
    print(f"Device={device} | train_shards={len(train_shards)} | val_shards={len(val_shards)}", flush=True)

    train_ds = ShardCubeDataset(
        train_shards,
        crop_size=crop_size,
        normalization_scheme=norm_scheme,
        augment=True,
        seed=seed,
        max_uv_samples=max_uv_samples,
        max_uv_bce_samples=max_uv_bce_samples,
        max_uv_rank_samples=max_uv_rank_samples,
        physics_aug_cfg=physics_aug_cfg,
        strict_m7_flag=strict_m7_flag,
    )
    val_ds = ShardCubeDataset(
        val_shards,
        crop_size=crop_size,
        normalization_scheme=norm_scheme,
        augment=False,
        seed=seed + 1,
        max_uv_samples=max_uv_samples,
        max_uv_bce_samples=max_uv_bce_samples,
        max_uv_rank_samples=max_uv_rank_samples,
        physics_aug_cfg=None,
        strict_m7_flag=strict_m7_flag,
    )

    epoch_sampler: QuotaEpochSampler | None = None
    if domain_weights and ledger_meta_by_stem and len(train_shards) > 1:
        shard_doms = [str(ledger_meta_by_stem.get(sp.stem, {}).get("domain", sp.name.split("_")[0])) for sp in train_shards]
        shard_scrolls = [str(ledger_meta_by_stem.get(sp.stem, {}).get("scroll_id", sp.name.split("_")[0])) for sp in train_shards]
        shard_segs = [
            f"{ledger_meta_by_stem.get(sp.stem, {}).get('scroll_id', '')}:{ledger_meta_by_stem.get(sp.stem, {}).get('segment_id', '')}"
            for sp in train_shards
        ]
        epoch_sampler = QuotaEpochSampler(
            shard_doms,
            shard_scrolls,
            domain_weights,
            num_samples=len(train_shards),
            max_scroll_share=max_scroll_share,
            seed=seed,
            strict_cap=strict_scroll_cap,
            max_repeats_per_item=max_repeats_per_cube,
            segments=shard_segs if max_segment_share < 0.999 else None,
            max_segment_share=max_segment_share,
            group_scroll_families=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=epoch_sampler, num_workers=num_workers, pin_memory=(device.type == "cuda")
        )
        print(
            f"Using strict QuotaEpochSampler (family_cap={max_scroll_share:.0%}, strict={strict_scroll_cap}, "
            f"max_rep={max_repeats_per_cube}): {epoch_sampler.domain_quotas}",
            flush=True,
        )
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
    planned_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    total_steps = min(planned_steps, int(max_optimizer_steps)) if max_optimizer_steps is not None else planned_steps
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
        if reset_optimizer and reset_ink_readout and hasattr(model, "reset_ink_readout"):
            model.reset_ink_readout()
            ema_model.load_state_dict(model.state_dict())
            print("Re-initialized final decoder 1x1x1 ink_head readout for branch repair.", flush=True)
        print(
            f"Resumed from {resume_path} at epoch {start_epoch} "
            f"(best_val_auc={best_val_auc:.4f}, best_sharp={best_sharp_score:.4f})",
            flush=True,
        )

    # Optional L2-SP anchor regularization anchored strictly to `l2sp_anchor_path` (or warm-start weights)
    l2sp_anchor: L2SPAnchor | None = None
    if l2sp_lambdas:
        if l2sp_anchor_path is not None and l2sp_anchor_path.exists():
            a_ckpt = torch.load(l2sp_anchor_path, map_location="cpu", weights_only=False)
            anchor_sd = a_ckpt.get("ema_model", a_ckpt.get("model", a_ckpt))
            del a_ckpt
        else:
            anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        l2sp_anchor = L2SPAnchor(model, anchor_sd, l2sp_lambdas, device=device)
        del anchor_sd
        print(
            f"Enabled L2-SP anchor ({ {g: len(v) for g, v in l2sp_anchor.groups.items()} } tensors, lambdas={l2sp_anchor.lambdas})",
            flush=True,
        )

    # Save exact reproducible config snapshot for Round 9 auditing
    cfg_snap = {
        "arch": arch,
        "crop_size": crop_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "weight_decay": weight_decay,
        "ema_decay": ema_decay,
        "seed": seed,
        "freeze_backbone": freeze_backbone,
        "unfreeze_last_blocks": unfreeze_last_blocks,
        "unfreeze_vit_blocks": unfreeze_vit_blocks,
        "unfreeze_cnn_stages": unfreeze_cnn_stages,
        "unfreeze_norm": unfreeze_norm,
        "unfreeze_dense_head": unfreeze_dense_head,
        "backbone_lr_mult": backbone_lr_mult,
        "dense_head_lr_mult": dense_head_lr_mult,
        "max_scroll_share": max_scroll_share,
        "strict_scroll_cap": strict_scroll_cap,
        "max_repeats_per_cube": max_repeats_per_cube,
        "domain_weights": domain_weights,
        "loss_kwargs": loss_kwargs,
        "l2sp_lambdas": l2sp_lambdas,
        "l2sp_anchor_path": str(l2sp_anchor_path) if l2sp_anchor_path else None,
        "physics_aug_cfg": physics_aug_cfg.to_dict() if physics_aug_cfg is not None else None,
        "max_optimizer_steps": max_optimizer_steps,
        "train_shards_count": len(train_shards),
        "val_shards_count": len(val_shards),
        "val_cube_ids": [p.stem for p in val_shards],
    }
    (out_dir / "train_config_snapshot.json").write_text(json.dumps(cfg_snap, indent=2) + "\n", encoding="utf-8")

    def _extract_uv_batch(batch_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        uv_keys = (
            "uv_zyx", "uv_normals_zyx", "uv_ink_target", "uv_tile_id", "uv_disagree", "uv_valid",
            "uv_bce_zyx", "uv_bce_normals_zyx", "uv_bce_ink_target", "uv_bce_tile_id", "uv_bce_disagree", "uv_bce_valid",
            "uv_rank_zyx", "uv_rank_normals_zyx", "uv_rank_ink_target", "uv_rank_tile_id", "uv_rank_disagree", "uv_rank_valid",
        )
        uv_b = {k: batch_dict[k].to(device, non_blocking=True) for k in uv_keys if k in batch_dict}
        return uv_b if uv_b else None

    stop_early = False
    for epoch in range(start_epoch, epochs + 1):
        train_ds.set_epoch(epoch)
        if epoch_sampler is not None:
            epoch_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_metric_sums: dict[str, float] = {}
        l2sp_last_stats: dict[str, float] = {}
        n_batches = 0
        total_loader_steps = len(train_loader)
        rem_steps = total_loader_steps % grad_accum

        for step_idx, batch in enumerate(train_loader, start=1):
            ct = batch["ct"].to(device, non_blocking=True)
            ink_t = batch["ink_target"].to(device, non_blocking=True)
            ink_m = batch["ink_mask"].to(device, non_blocking=True)
            ink_lw = batch["ink_loss_weight"].to(device, non_blocking=True)
            dis_v = batch["reader_disagreement"].to(device, non_blocking=True)
            surf_t = batch["surface_target"].to(device, non_blocking=True)
            surf_m = batch["surface_mask"].to(device, non_blocking=True)
            off_m = batch["offsheet_neg_mask"].to(device, non_blocking=True)
            air_m = batch["air_neg_mask"].to(device, non_blocking=True)
            is_cur = batch["is_curated"].to(device, non_blocking=True)
            src_w = batch["source_weight"].to(device, non_blocking=True)
            has_m7 = batch["has_valid_m7"].to(device, non_blocking=True)
            lk_id = batch["label_kind"].to(device, non_blocking=True)
            uv_batch = _extract_uv_batch(batch)

            window_size = rem_steps if (rem_steps != 0 and step_idx > total_loader_steps - rem_steps) else grad_accum
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(ct, return_diagnostics=True) if (return_diagnostics and arch == "dinovol") else model(ct)
                loss, loss_m = criterion(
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
                    has_valid_m7=has_m7,
                    label_kind=lk_id,
                    reader_disagreement=dis_v,
                )
                scaled_loss = loss / float(window_size)

            scaler.scale(scaled_loss).backward()
            train_loss_sum += float(loss.detach().item())
            for mk, mv in loss_m.items():
                train_metric_sums[mk] = train_metric_sums.get(mk, 0.0) + float(mv)
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == total_loader_steps:
                scaler.unscale_(optimizer)
                if l2sp_anchor is not None:
                    l2sp_last_stats = l2sp_anchor.apply_grad_and_measure()
                    if (global_step + 1) % 50 == 0 or global_step == 0:
                        print(f"  [L2-SP step={global_step + 1}] {l2sp_last_stats}", flush=True)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update_ema(ema_model, model, decay=min(ema_decay, 1.0 - 1.0 / (global_step + 10.0)))
                global_step += 1
                if max_optimizer_steps is not None and global_step >= int(max_optimizer_steps):
                    stop_early = True
                    break

        if epoch_sampler is not None and epoch_sampler.last_epoch_stats:
            es = epoch_sampler.last_epoch_stats
            print(
                f"  [Sampler ep={epoch:02d}] draws={es['total_draws']} unique={es['unique_cubes']} "
                f"({es['unique_coverage']:.1%}) max_rep={es['max_item_repeats']} "
                f"families={es['family_shares']}",
                flush=True,
            )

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
                dis_v = batch["reader_disagreement"].to(device, non_blocking=True)
                surf_t = batch["surface_target"].to(device, non_blocking=True)
                surf_m = batch["surface_mask"].to(device, non_blocking=True)
                off_m = batch["offsheet_neg_mask"].to(device, non_blocking=True)
                air_m = batch["air_neg_mask"].to(device, non_blocking=True)
                is_cur = batch["is_curated"].to(device, non_blocking=True)
                src_w = batch["source_weight"].to(device, non_blocking=True)
                has_m7 = batch["has_valid_m7"].to(device, non_blocking=True)
                lk_id = batch["label_kind"].to(device, non_blocking=True)
                uv_val_batch = _extract_uv_batch(batch)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    outputs = ema_model(ct, return_diagnostics=True) if (return_diagnostics and arch == "dinovol") else ema_model(ct)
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
                        has_valid_m7=has_m7,
                        label_kind=lk_id,
                        reader_disagreement=dis_v,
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
            "global_step": global_step,
            "train_loss": round(avg_train, 5),
            "train_loss_breakdown": {k: round(v / max(1, n_batches), 5) for k, v in sorted(train_metric_sums.items())},
            "l2sp_stats": l2sp_last_stats,
            "sampler_stats": epoch_sampler.last_epoch_stats if epoch_sampler is not None else {},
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
        if stop_early:
            print(f"Reached max_optimizer_steps={max_optimizer_steps}; ending training cleanly.", flush=True)
            break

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
