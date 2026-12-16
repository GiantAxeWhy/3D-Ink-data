"""WiSE-FT (Weight-Space Ensembling) for same-architecture EMA checkpoints.

Interpolates floating-point parameters cleanly:
  `theta_alpha = (1 - alpha) * theta_A + alpha * theta_B`
Preserves non-float buffers from `theta_A`, drops optimizer/scheduler state, validates exact key &
shape parity, and records full SHA-256 provenance of both parent checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def interpolate_ema_checkpoints(
    ckpt_a_path: Path,
    ckpt_b_path: Path,
    alpha: float,
    out_path: Path,
) -> dict[str, Any]:
    """Interpolate EMA weights `(1 - alpha) * A + alpha * B` and save a clean inference checkpoint."""
    alpha_f = float(alpha)
    if not (0.0 <= alpha_f <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha_f}")

    ck_a = torch.load(ckpt_a_path, map_location="cpu", weights_only=False)
    ck_b = torch.load(ckpt_b_path, map_location="cpu", weights_only=False)

    sd_a = ck_a.get("ema_model", ck_a.get("model"))
    sd_b = ck_b.get("ema_model", ck_b.get("model"))
    if not isinstance(sd_a, dict) or not isinstance(sd_b, dict):
        raise ValueError("Both checkpoints must contain 'ema_model' or 'model' state_dict.")

    keys_a = set(sd_a.keys())
    keys_b = set(sd_b.keys())
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)[:5]
        only_b = sorted(keys_b - keys_a)[:5]
        raise ValueError(f"State-dict key mismatch between A and B: only_a={only_a}, only_b={only_b}")

    merged: dict[str, torch.Tensor] = {}
    n_interp = 0
    n_copied = 0
    for k in sd_a:
        ta = sd_a[k]
        tb = sd_b[k]
        if tuple(ta.shape) != tuple(tb.shape):
            raise ValueError(f"Shape mismatch for key {k!r}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
        if torch.is_floating_point(ta) and torch.is_floating_point(tb):
            val = (1.0 - alpha_f) * ta.float() + alpha_f * tb.float()
            merged[k] = val.to(dtype=ta.dtype)
            n_interp += 1
        else:
            merged[k] = ta.clone()
            n_copied += 1

    provenance = {
        "method": "wise_ft_ema",
        "alpha": alpha_f,
        "parent_a": str(ckpt_a_path.name),
        "parent_a_sha256": sha256_file(ckpt_a_path),
        "parent_b": str(ckpt_b_path.name),
        "parent_b_sha256": sha256_file(ckpt_b_path),
        "interpolated_tensors": n_interp,
        "non_float_buffers_copied": n_copied,
    }
    payload = {
        "arch": ck_a.get("arch", "dinovol"),
        "normalization_scheme": ck_a.get("normalization_scheme", "robust"),
        "crop_size": ck_a.get("crop_size", 192),
        "model_config": ck_a.get("model_config"),
        "model": merged,
        "ema_model": merged,
        "wise_ft_provenance": provenance,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_p)
    tmp_p.replace(out_path)
    provenance["out_path"] = str(out_path)
    provenance["out_sha256"] = sha256_file(out_path)
    return provenance


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WiSE-FT weight-space interpolation for same-architecture EMA checkpoints")
    ap.add_argument("--ckpt-a", type=Path, required=True, help="Anchor checkpoint (alpha=0.0, e.g., R6 EMA)")
    ap.add_argument("--ckpt-b", type=Path, required=True, help="Fine-tuned checkpoint (alpha=1.0, e.g., 8r6_ft EMA)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.35, 0.50, 0.65])
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/wise_ft"))
    ap.add_argument("--prefix", type=str, default="wise_r6_ft")
    args = ap.parse_args(argv)

    results = []
    for a in args.alphas:
        tag = f"{int(round(a * 100)):02d}"
        out_p = args.out_dir / f"{args.prefix}_a{tag}.pt"
        prov = interpolate_ema_checkpoints(args.ckpt_a, args.ckpt_b, a, out_p)
        results.append(prov)
        print(f"Saved WiSE-FT alpha={a:.2f} -> {out_p} (sha256={prov['out_sha256'][:16]}...)", flush=True)

    meta_p = args.out_dir / f"{args.prefix}_manifest.json"
    meta_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
