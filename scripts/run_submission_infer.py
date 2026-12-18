"""Official Single-Command Submission Inference Runner — Vesuvius Challenge 3D Ink Detection Prize.

Runs our frozen, strictly rule-compliant Round 9 Stage 3 ATLAS-Generalist 3-model fixed-weight ensemble
(`v1.1-submission`: `0.55 x R6 + 0.30 x R9C_ATLAS + 0.15 x 8b_ep04`, `a = 0.00`) directly on raw 3D CT
OME-Zarr volumes (whole volume OR any `--z-range Z0 Z1` z-ROI), with `--release v1.0-submission` also
preserved for exact reproduction of our initial baseline:
  - Input crop: `192^3` (`1.798 mm @ 9.362 um` / `1.659 mm @ 8.640 um` <= `2.5 mm` hard limit)
  - Zero segmentation, zero mesh, zero external context (strictly crop-local robust normalization)
  - Adjacent crop blending: 3D separable Gaussian weighting (`overlap=0.50`, `tile_mode=centered`, `4x TTA`)
  - Preferred slab thickness around the recto for rendering predictions: `+/-1.5 voxels` (`3 voxels` total centered at `d=0`, `~28 um`)
  - Identical frozen checkpoints & fixed weights across every evaluation scroll

Checkpoints are automatically fetched from the official GitHub Release (`v1.1-submission` by default)
on first run and verified against pinned SHA-256 digests before inference begins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

from ink3d.compliance import validate_crop_physical_size
from ink3d.infer import run_volume_inference

RELEASE_TAG = "v1.1-submission"
RELEASE_BASE_URL = f"https://github.com/GiantAxeWhy/3D-Ink-data/releases/download/{RELEASE_TAG}"

SUBMISSION_RELEASES: dict[str, list[dict[str, Any]]] = {
    # Round 9 Stage 3 ATLAS-Generalist Champion (`ABC_55_30_15|gate=self|a=0.00`):
    # Macro L64 = 0.7810 (+1.18), Native L64 = 0.7634 (+2.61), Native AUC = 0.7516 (+2.49),
    # Unseen Blind PHerc0306B = 0.6906 / 0.7617 (+4.66 / +3.47), Unseen Native 9.36um = 0.7152 / 0.7088 (+2.36 / +4.24)
    "v1.1-submission": [
        {
            "name": "R6_305k_v2",
            "filename": "round6b_305k_c192_best.pt",
            "weight": 0.55,
            "sha256": "943729e9f297fcd05fdaec0827ddbbd829687ce8840360c10abf4a7e2daa9dc9",
            "bytes": 406827285,
            "backbone": "scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt (v2, 4-skip)",
        },
        {
            "name": "R9C_ATLAS_305k_v2",
            "filename": "round9_9c_atlas_best.pt",
            "weight": 0.30,
            "sha256": "3f49b1870d15c2aef370984091adf38ed3b46ff34b0ff27c82a16849e1da7d63",
            "bytes": 277307523,
            "backbone": "scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt (v2, 4-skip, Stage 3 ATLAS-15k + 3D physics aug + L2-SP)",
        },
        {
            "name": "R8_8b_ep04",
            "filename": "round8_8b_ema_ep04.pt",
            "weight": 0.15,
            "sha256": "932d225ec0a8942d67ec457007446ce6f7ca70f2ce6f95f4c02fbfdb7a3ad5f6",
            "bytes": 282484939,
            "backbone": "scrollprize/dinovol_8um_ps192_102126/teacher_step_640000.pt (v3, 3-skip)",
        },
    ],
    # Preserved initial baseline (`triple_r7_20|gate=self|a=0.00`: Macro AUC = 0.7803, Macro AP = 0.6688)
    "v1.0-submission": [
        {
            "name": "R6_305k_v2",
            "filename": "round6b_305k_c192_best.pt",
            "weight": 0.44,
            "sha256": "943729e9f297fcd05fdaec0827ddbbd829687ce8840360c10abf4a7e2daa9dc9",
            "bytes": 406827285,
            "backbone": "scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt (v2, 4-skip)",
        },
        {
            "name": "R8B_8r6_ft_ep05",
            "filename": "round8b_8r6_ft_ema_ep05.pt",
            "weight": 0.36,
            "sha256": "b53e201a4e28c62548bf8a6882863594d9ced318c7711f5d98cc39ce99bd09ff",
            "bytes": 119175819,
            "backbone": "scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt (v2, 4-skip)",
        },
        {
            "name": "R8_8b_ep04",
            "filename": "round8_8b_ema_ep04.pt",
            "weight": 0.20,
            "sha256": "932d225ec0a8942d67ec457007446ce6f7ca70f2ce6f95f4c02fbfdb7a3ad5f6",
            "bytes": 282484939,
            "backbone": "scrollprize/dinovol_8um_ps192_102126/teacher_step_640000.pt (v3, 3-skip)",
        },
    ],
}

SUBMISSION_MODELS: list[dict[str, Any]] = SUBMISSION_RELEASES[RELEASE_TAG]

FROZEN_CROP_SIZE = 192
FROZEN_OVERLAP = 0.50
FROZEN_TTA_MODE = 4
FROZEN_TILE_MODE = "centered"
FROZEN_SURFACE_GATE_ALPHA = 0.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_submission_weights(
    weights_dir: Path,
    *,
    release_tag: str = RELEASE_TAG,
    download_missing: bool = True,
    verify_sha256: bool = True,
) -> list[Path]:
    """Ensure all 3 frozen submission checkpoints exist locally and match pinned SHA-256 digests."""
    if release_tag not in SUBMISSION_RELEASES:
        raise ValueError(f"Unknown release_tag={release_tag!r}; choose from {sorted(SUBMISSION_RELEASES)}")
    models = SUBMISSION_RELEASES[release_tag]
    base_url = f"https://github.com/GiantAxeWhy/3D-Ink-data/releases/download/{release_tag}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for spec in models:
        fn = str(spec["filename"])
        dst = weights_dir / fn
        if not dst.exists():
            if not download_missing:
                raise FileNotFoundError(f"Missing required submission checkpoint: {dst}")
            url = f"{base_url}/{fn}"
            print(f"Downloading {fn} ({spec['bytes'] / 1e6:.1f} MB) from {url} ...", flush=True)
            tmp = dst.with_suffix(".pt.part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dst)
        if verify_sha256:
            expected = str(spec["sha256"])
            actual = sha256_file(dst)
            if not expected.startswith("PENDING_") and actual != expected:
                raise RuntimeError(
                    f"SHA-256 mismatch for {dst}: expected {expected}, got {actual}. "
                    f"Delete the corrupted file and re-run."
                )
            print(f"Verified [{release_tag}] {fn} ({dst.stat().st_size / 1e6:.1f} MB, sha256={actual[:16]}...)", flush=True)
        paths.append(dst)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Official Vesuvius Challenge 3D Ink Detection Prize Submission Inference Runner"
    )
    ap.add_argument(
        "--input-zarr",
        type=str,
        default=None,
        help="Input raw CT OME-Zarr path or remote URL (e.g. s3:// or https://dl.ash2txt.org/.../volume.zarr)",
    )
    ap.add_argument("--output-zarr", type=Path, default=None, help="Output 3D volumetric ink OME-Zarr path")
    ap.add_argument(
        "--pixel-size-um",
        type=float,
        default=9.362,
        help="Voxel spacing in microns (e.g. 9.362 or 8.640; hard-checked against 2.5 mm limit)",
    )
    ap.add_argument("--level", type=int, default=0, help="OME-Zarr pyramid level (default: 0 for native 8-9.6 um scans)")
    ap.add_argument("--z-range", type=int, nargs=2, default=None, metavar=("Z0", "Z1"), help="Optional Z-ROI [Z0, Z1)")
    ap.add_argument("--y-range", type=int, nargs=2, default=None, metavar=("Y0", "Y1"), help="Optional Y-ROI [Y0, Y1)")
    ap.add_argument("--x-range", type=int, nargs=2, default=None, metavar=("X0", "X1"), help="Optional X-ROI [X0, X1)")
    ap.add_argument("--weights-dir", type=Path, default=Path("weights"), help="Local directory to cache/load weights")
    ap.add_argument(
        "--release",
        choices=tuple(SUBMISSION_RELEASES.keys()),
        default=RELEASE_TAG,
        help=f"Frozen submission release to run (default: {RELEASE_TAG})",
    )
    ap.add_argument("--xy-block-size", type=int, default=1024, help="Bounded host-RAM XY macro-block size (default: 1024)")
    ap.add_argument("--device", type=str, default=None, help="PyTorch device (default: cuda if available else cpu)")
    ap.add_argument("--no-download", action="store_true", help="Do not auto-download missing weights")
    ap.add_argument("--verify-only", action="store_true", help="Only verify crop compliance & weight checksums and exit")
    args = ap.parse_args(argv)

    phys = validate_crop_physical_size((FROZEN_CROP_SIZE, FROZEN_CROP_SIZE, FROZEN_CROP_SIZE), args.pixel_size_um)
    print(
        f"Compliance check PASSED [{args.release}]: {FROZEN_CROP_SIZE}^3 @ {args.pixel_size_um:.3f} um = "
        f"{phys['max_mm']:.4f} mm <= 2.5000 mm",
        flush=True,
    )

    ckpt_paths = ensure_submission_weights(
        args.weights_dir,
        release_tag=args.release,
        download_missing=not args.no_download,
        verify_sha256=True,
    )
    if args.verify_only:
        print(f"All 3 frozen [{args.release}] submission weights verified cleanly. Ready for whole-volume or z-ROI inference.", flush=True)
        return 0

    if not args.input_zarr or args.output_zarr is None:
        ap.error("--input-zarr and --output-zarr are required unless --verify-only is specified")

    weights = [float(spec["weight"]) for spec in SUBMISSION_RELEASES[args.release]]
    summary = run_volume_inference(
        input_zarr=args.input_zarr,
        checkpoint_path=ckpt_paths,
        output_zarr=args.output_zarr,
        ensemble_weights=weights,
        pixel_size_um=args.pixel_size_um,
        crop_size=FROZEN_CROP_SIZE,
        overlap=FROZEN_OVERLAP,
        z_range=tuple(args.z_range) if args.z_range else None,
        y_range=tuple(args.y_range) if args.y_range else None,
        x_range=tuple(args.x_range) if args.x_range else None,
        level=args.level,
        xy_block_size=args.xy_block_size,
        tta_mode=FROZEN_TTA_MODE,
        surface_gate_alpha=FROZEN_SURFACE_GATE_ALPHA,
        tile_mode=FROZEN_TILE_MODE,
        device_str=args.device,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
