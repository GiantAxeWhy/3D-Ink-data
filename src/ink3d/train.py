"""Reproducible BF16 training loop for multi-task 3D volumetric ink detection."""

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
from torch.utils.data import DataLoader, Dataset

from ink3d.compliance import audit_ledger_file, validate_crop_physical_size
from ink3d.losses import Ink3DMultiTaskLoss
from ink3d.models.resunet3d import InkSurfaceResUNet3D, ModelConfig
from ink3d.zarr_io import normalize_crop_percentile


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ShardCubeDataset(Dataset):
    """Loads pre-built `.npz` 3D training cubes with online 3D augmentation."""

    def __init__(
        self,
        shard_paths: list[Path],
        *,
        crop_size: int | None = None,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.shard_paths = shard_paths
        self.crop_size = crop_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.shard_paths)

    def _random_subcrop(self, arrays: list[np.ndarray], size: int) -> list[np.ndarray]:
        D, H, W = arrays[0].shape
        if D == size and H == size and W == size:
            return arrays
        if D < size or H < size or W < size:
            raise ValueError(f"Shard shape {(D, H, W)} smaller than requested crop_size={size}")
        z0 = int(self.rng.integers(0, D - size + 1)) if self.augment else (D - size) // 2
        y0 = int(self.rng.integers(0, H - size + 1)) if self.augment else (H - size) // 2
        x0 = int(self.rng.integers(0, W - size + 1)) if self.augment else (W - size) // 2
        return [a[z0 : z0 + size, y0 : y0 + size, x0 : x0 + size] for a in arrays]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        with np.load(self.shard_paths[idx]) as data:
            ct = data["ct"]
            ink_t = data["ink_target"].astype(np.float32) / 255.0
            ink_m = data["ink_mask"].astype(np.float32) / 255.0
            surf_t = data["surface_target"].astype(np.float32) / 255.0
            off_m = data["offsheet_neg_mask"].astype(np.float32)

        arrays = [ct, ink_t, ink_m, surf_t, off_m]
        if self.crop_size is not None:
            arrays = self._random_subcrop(arrays, self.crop_size)
        ct, ink_t, ink_m, surf_t, off_m = arrays

        # Strictly crop-local normalization matching inference
        ct_norm = normalize_crop_percentile(ct)

        if self.augment:
            # Random 3D axis flips
            for axis in (0, 1, 2):
                if self.rng.random() < 0.5:
                    ct_norm = np.flip(ct_norm, axis=axis)
                    ink_t = np.flip(ink_t, axis=axis)
                    ink_m = np.flip(ink_m, axis=axis)
                    surf_t = np.flip(surf_t, axis=axis)
                    off_m = np.flip(off_m, axis=axis)

            # Random 90-degree rotation in a randomly chosen plane
            k = int(self.rng.integers(0, 4))
            if k > 0:
                plane = ((0, 1), (0, 2), (1, 2))[int(self.rng.integers(0, 3))]
                ct_norm = np.rot90(ct_norm, k=k, axes=plane)
                ink_t = np.rot90(ink_t, k=k, axes=plane)
                ink_m = np.rot90(ink_m, k=k, axes=plane)
                surf_t = np.rot90(surf_t, k=k, axes=plane)
                off_m = np.rot90(off_m, k=k, axes=plane)

            # Intensity / beamline contrast jitter (helps cross-scroll 8.64um <-> 9.36um generalization)
            if self.rng.random() < 0.7:
                gamma = float(self.rng.uniform(0.82, 1.22))
                gain = float(self.rng.uniform(0.90, 1.10))
                bias = float(self.rng.uniform(-0.05, 0.05))
                ct_norm = np.clip((ct_norm ** gamma) * gain + bias, 0.0, 1.0)
            if self.rng.random() < 0.4:
                sigma = float(self.rng.uniform(0.005, 0.03))
                ct_norm = np.clip(ct_norm + self.rng.normal(0.0, sigma, size=ct_norm.shape).astype(np.float32), 0.0, 1.0)

        return {
            "ct": torch.from_numpy(np.ascontiguousarray(ct_norm)).unsqueeze(0),
            "ink_target": torch.from_numpy(np.ascontiguousarray(ink_t)).unsqueeze(0),
            "ink_mask": torch.from_numpy(np.ascontiguousarray(ink_m)).unsqueeze(0),
            "surface_target": torch.from_numpy(np.ascontiguousarray(surf_t)).unsqueeze(0),
            "offsheet_neg_mask": torch.from_numpy(np.ascontiguousarray(off_m)).unsqueeze(0),
        }


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def compute_masked_dice(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, thresh: float = 0.5) -> float:
    on_sheet = mask >= 0.9
    if on_sheet.sum() == 0:
        return 0.0
    pred = (torch.sigmoid(logits) >= thresh) & on_sheet
    gt = (target >= thresh) & on_sheet
    inter = (pred & gt).sum().item()
    denom = pred.sum().item() + gt.sum().item()
    return (2.0 * inter + 1e-6) / (denom + 1e-6)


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

    # Deterministic fallback split when only one scroll is present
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
    device_str: str | None = None,
) -> Path:
    """Run full training loop with compliance gate, EMA, cosine LR, and checkpointing."""
    seed_everything(seed)
    validate_crop_physical_size((crop_size, crop_size, crop_size), max_pixel_size_um)

    if ledger_path is not None and ledger_path.exists():
        count, violations = audit_ledger_file(ledger_path)
        if violations:
            raise RuntimeError(f"Refusing to train — compliance audit FAILED: {violations[:3]}")
        print(f"Compliance pre-flight PASSED ({count} audited training cubes, 0 violations).")

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = use_amp and device.type == "cuda"
    # Use BF16 only on native Ampere+ GPUs (sm_80+); Turing (e.g. RTX 2060S) is faster with native TensorCore FP16
    native_bf16 = amp_enabled and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    train_shards, val_shards = split_shards_by_scroll(shards_dir, set(val_scrolls or []))
    print(f"Device={device} | AMP={amp_enabled} ({amp_dtype}) | train_shards={len(train_shards)} | val_shards={len(val_shards)}")

    train_ds = ShardCubeDataset(train_shards, crop_size=crop_size, augment=True, seed=seed)
    val_ds = ShardCubeDataset(val_shards, crop_size=crop_size, augment=False, seed=seed + 1)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

    model_cfg = ModelConfig(
        base_channels=base_channels,
        predict_surface=True,
        grad_checkpoint=grad_checkpoint,
    )
    model = InkSurfaceResUNet3D(model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model InkSurfaceResUNet3D(base={base_channels}, grad_ckpt={grad_checkpoint}): {n_params:.2f}M params")

    criterion = Ink3DMultiTaskLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup_steps = min(max(1, total_steps // 10), 200)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_dice = -1.0
    best_path = out_dir / "best.pt"
    history: list[dict[str, Any]] = []
    global_step = 0
    start_epoch = 1

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val_dice = float(ckpt.get("val_dice_ema", -1.0))
        hist_file = out_dir / "train_history.json"
        if hist_file.exists():
            history = json.loads(hist_file.read_text(encoding="utf-8"))
        print(f"Resumed from {resume_path} at epoch {start_epoch} (global_step={global_step}, best_val_dice={best_val_dice:.4f})")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            ct = batch["ct"].to(device, non_blocking=True)
            ink_t = batch["ink_target"].to(device, non_blocking=True)
            ink_m = batch["ink_mask"].to(device, non_blocking=True)
            surf_t = batch["surface_target"].to(device, non_blocking=True)
            off_m = batch["offsheet_neg_mask"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(ct)
                loss, _ = criterion(outputs, ink_t, ink_m, surface_target=surf_t, offsheet_neg_mask=off_m)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            train_loss_sum += float(loss.detach().item())
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update_ema(ema_model, model, decay=min(ema_decay, 1.0 - 1.0 / (global_step + 10.0)))
                global_step += 1

        # Validation using EMA weights
        ema_model.eval()
        val_loss_sum = 0.0
        val_dice_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                ct = batch["ct"].to(device, non_blocking=True)
                ink_t = batch["ink_target"].to(device, non_blocking=True)
                ink_m = batch["ink_mask"].to(device, non_blocking=True)
                surf_t = batch["surface_target"].to(device, non_blocking=True)
                off_m = batch["offsheet_neg_mask"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    outputs = ema_model(ct)
                    vloss, _ = criterion(outputs, ink_t, ink_m, surface_target=surf_t, offsheet_neg_mask=off_m)
                val_loss_sum += float(vloss.item())
                val_dice_sum += compute_masked_dice(outputs["ink_logits"], ink_t, ink_m)

        avg_train = train_loss_sum / max(1, n_batches)
        avg_val = val_loss_sum / max(1, len(val_loader))
        avg_dice = val_dice_sum / max(1, len(val_loader))
        cur_lr = scheduler.get_last_lr()[0]

        rec = {
            "epoch": epoch,
            "train_loss": round(avg_train, 5),
            "val_loss": round(avg_val, 5),
            "val_dice_ema": round(avg_dice, 5),
            "lr": cur_lr,
        }
        history.append(rec)
        print(f"Epoch {epoch:03d}/{epochs:03d} | train_loss={avg_train:.4f} | val_loss={avg_val:.4f} | val_dice={avg_dice:.4f} | lr={cur_lr:.2e}")

        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "seed": seed,
            "crop_size": crop_size,
            "model_config": model_cfg.to_dict(),
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "val_dice_ema": avg_dice,
        }
        torch.save(ckpt_payload, out_dir / "latest.pt")
        (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if avg_dice >= best_val_dice:
            best_val_dice = avg_dice
            torch.save(ckpt_payload, best_path)

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Training complete. Best EMA val_dice={best_val_dice:.4f} saved to {best_path}")
    return best_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train rule-compliant 3D volumetric ink detector")
    ap.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/resunet3d_v1"))
    ap.add_argument("--ledger", type=Path, default=Path("manifests/training_regions_used.json"))
    ap.add_argument("--val-scrolls", nargs="*", default=["PHerc0814"], help="Hold-out scroll(s) for cross-scroll validation")
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--base-channels", type=int, default=32)
    ap.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing for 8 GB GPUs")
    ap.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path (e.g. latest.pt) to resume")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args(argv)

    train_model(
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        ledger_path=args.ledger,
        val_scrolls=args.val_scrolls,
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
