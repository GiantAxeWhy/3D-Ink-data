"""End-to-end compliance, projection, model, training, and z-ROI inference tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
import zarr

from ink3d.compliance import (
    ComplianceError,
    TrainingRegion,
    audit_ledger_file,
    load_reserved_rules,
    validate_crop_physical_size,
    validate_training_region,
)
from ink3d.infer import run_volume_inference
from ink3d.losses import Ink3DMultiTaskLoss
from ink3d.models.resunet3d import InkSurfaceResUNet3D, ModelConfig
from ink3d.tifxyz_projector import TifXYZSurface, project_2d_ink_to_3d_crop
from ink3d.train import train_model
from ink3d.zarr_io import normalize_crop_percentile


def test_reserved_manifest_covers_all_13_gp_scrolls() -> None:
    reserved_scrolls, rules = load_reserved_rules()
    assert len(reserved_scrolls) == 13
    # 13 primary GP volumes + PHerc1203 sibling 2.403 um volume
    assert len(rules) == 14
    for (sid, vid), rule in rules.items():
        assert rule.shape_zyx[0] > 0
        if rule.policy == "reserve_top_third":
            assert rule.z_reserved_min == (rule.shape_zyx[0] * 2) // 3
        else:
            assert rule.z_reserved_min == 0


def test_compliance_fails_closed_on_planted_reserved_violations() -> None:
    # 1. Default strict mode rejects ANY GP scroll even in bottom third
    gp_bottom = TrainingRegion("PHerc0125", "20250821151825", 100, 228, 100, 228, 100, 228, 9.362)
    with pytest.raises(ComplianceError):
        validate_training_region(gp_bottom, allow_gp_bottom_two_thirds=False)

    # 2. Even with allow_gp_bottom_two_thirds=True, crossing top-third fails closed
    gp_top = TrainingRegion("PHerc0125", "20250821151825", 13800, 13928, 100, 228, 100, 228, 9.362)
    with pytest.raises(ComplianceError):
        validate_training_region(gp_top, allow_gp_bottom_two_thirds=True)

    # 3. Sibling 2.403 um scan of PHerc1203 is always blocked
    sibling = TrainingRegion("PHerc1203", "20260319130212", 100, 228, 100, 228, 100, 228, 2.403)
    with pytest.raises(ComplianceError):
        validate_training_region(sibling, allow_gp_bottom_two_thirds=True)

    # 4. Non-GP training scroll passes cleanly
    ok = TrainingRegion("PHerc0139", "20250728140407", 5000, 5128, 1000, 1128, 1000, 1128, 9.362)
    validate_training_region(ok)


def test_physical_crop_size_2_5mm_enforcement() -> None:
    # 256 voxels at 9.362 um = 2.397 mm -> valid
    res = validate_crop_physical_size((256, 256, 256), 9.362)
    assert res["max_mm"] < 2.5

    # 268 voxels at 9.362 um = 2.509 mm -> MUST fail
    with pytest.raises(ComplianceError):
        validate_crop_physical_size((268, 268, 268), 9.362)

    # 289 voxels at 8.640 um = 2.497 mm -> valid; 290 = 2.5056 mm -> MUST fail
    validate_crop_physical_size((289, 289, 289), 8.640)
    with pytest.raises(ComplianceError):
        validate_crop_physical_size((290, 290, 290), 8.640)


def test_tifxyz_2d_to_3d_projection_localizes_ink_and_offsheet_guard() -> None:
    # Build a synthetic flat papyrus sheet at y = 32 inside a 64^3 crop:
    # x = u, z = v, y = 32.0 + 2.0 * sin(u / 10)
    H_ink, W_ink = 40, 40
    scale = 0.25  # 10x10 coarse tifxyz grid -> 40x40 ink map
    gy = np.arange(0, 11, dtype=np.float32)
    gx = np.arange(0, 11, dtype=np.float32)
    vv, uu = np.meshgrid(gy / scale, gx / scale, indexing="ij")
    surf_z = 12.0 + vv
    surf_x = 12.0 + uu
    surf_y = 32.0 + 2.0 * np.sin(uu / 8.0)

    surface = TifXYZSurface(
        x=surf_x.astype(np.float32),
        y=surf_y.astype(np.float32),
        z=surf_z.astype(np.float32),
        valid=np.ones_like(surf_x, dtype=bool),
        scale_y=scale,
        scale_x=scale,
        bbox_xyz=((12.0, 30.0, 12.0), (52.0, 34.0, 52.0)),
        meta={"scale": [scale, scale]},
    )

    ink_2d = np.zeros((H_ink, W_ink), dtype=np.float32)
    ink_2d[12:28, 12:28] = 1.0  # Ink stroke block in center

    proj = project_2d_ink_to_3d_crop(
        surface,
        ink_2d,
        crop_origin_zyx=(0, 0, 0),
        crop_shape_zyx=(64, 64, 64),
        ink_slab_half_voxels=1.5,
        offsheet_guard_range=(3.5, 5.5),
    )

    assert proj.supervised_voxels > 500
    assert proj.positive_ink_voxels > 100
    # Off-sheet guard band MUST NOT overlap on-sheet positive ink
    assert np.all(proj.ink_target[proj.offsheet_neg_mask > 0] == 0.0)
    # Surface mask must lie tightly around y ~ 32 (zero far away at y=5 or y=58)
    assert proj.surface_target[:, 5, :].sum() == 0.0
    assert proj.surface_target[:, 58, :].sum() == 0.0
    assert proj.surface_target[:, 30:35, :].sum() > 200


def test_crop_local_normalization_ignores_outside_data() -> None:
    rng = np.random.default_rng(0)
    crop = rng.integers(500, 1500, size=(32, 32, 32), dtype=np.uint16)
    norm = normalize_crop_percentile(crop)
    assert norm.dtype == np.float32
    assert float(norm.min()) >= 0.0 and float(norm.max()) <= 1.0


def test_end_to_end_train_and_zroi_inference(tmp_path: Path) -> None:
    # Create 2 tiny synthetic 32^3 training shards + audited ledger
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(123)

    regions = []
    for i, scroll_id in enumerate(("PHerc0139", "PHerc0814")):
        ct = rng.integers(20, 240, size=(32, 32, 32), dtype=np.uint8)
        surf = np.zeros((32, 32, 32), dtype=np.uint8)
        surf[:, 15:18, :] = 255
        ink = np.zeros((32, 32, 32), dtype=np.uint8)
        ink[8:24, 15:18, 8:24] = 255
        mask = np.zeros((32, 32, 32), dtype=np.uint8)
        mask[:, 15:18, :] = 255
        off = np.zeros((32, 32, 32), dtype=np.uint8)
        off[:, 10:12, :] = 1
        off[:, 21:23, :] = 1

        fname = f"{scroll_id}_vol0_seg0_z{i*32}_y0_x0_c32.npz"
        np.savez_compressed(
            shards_dir / fname,
            ct=ct,
            ink_target=ink,
            ink_mask=mask,
            surface_target=surf,
            offsheet_neg_mask=off,
            pixel_size_um=np.float32(9.362),
        )
        regions.append(
            {
                "cube_id": fname[:-4],
                "scroll_id": scroll_id,
                "volume_id": "20250728140407" if scroll_id == "PHerc0139" else "20250804134230",
                "z0": i * 32,
                "z1": (i + 1) * 32,
                "y0": 0,
                "y1": 32,
                "x0": 0,
                "x1": 32,
                "pixel_size_um": 9.362,
            }
        )

    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text(json.dumps({"regions": regions}), encoding="utf-8")
    count, violations = audit_ledger_file(ledger_path)
    assert count == 2 and violations == []

    # Train lightweight model (base_channels=8, grad_checkpoint=True) for 1 epoch + resume 1 epoch on CPU
    ckpt_dir = tmp_path / "ckpt"
    best_pt = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_dir,
        ledger_path=ledger_path,
        val_scrolls=["PHerc0814"],
        crop_size=32,
        base_channels=8,
        grad_checkpoint=True,
        epochs=1,
        batch_size=1,
        grad_accum=1,
        num_workers=0,
        use_amp=False,
        device_str="cpu",
    )
    assert best_pt.exists()
    best_pt = train_model(
        shards_dir=shards_dir,
        out_dir=ckpt_dir,
        ledger_path=ledger_path,
        val_scrolls=["PHerc0814"],
        crop_size=32,
        base_channels=8,
        grad_checkpoint=True,
        resume_path=ckpt_dir / "latest.pt",
        epochs=2,
        batch_size=1,
        grad_accum=1,
        num_workers=0,
        use_amp=False,
        device_str="cpu",
    )
    assert best_pt.exists()

    # Create a synthetic local OME-Zarr volume (64 x 50 x 50) and run z-ROI inference
    # with xy_block_size=32 to exercise multi-block macro-streaming + Gaussian overlap blending
    in_zarr = tmp_path / "input.zarr"
    root = zarr.open_group(str(in_zarr), mode="w")
    if hasattr(root, "create_array"):
        vol_arr = root.create_array("0", shape=(64, 50, 50), chunks=(32, 32, 32), dtype="uint8", overwrite=True)
    else:
        vol_arr = root.create_dataset("0", shape=(64, 50, 50), chunks=(32, 32, 32), dtype="uint8")
    vol_arr[:] = rng.integers(10, 220, size=(64, 50, 50), dtype=np.uint8)

    out_zarr = tmp_path / "pred.zarr"
    summary = run_volume_inference(
        input_zarr=in_zarr,
        checkpoint_path=best_pt,
        output_zarr=out_zarr,
        pixel_size_um=9.362,
        crop_size=32,
        overlap=0.25,
        z_range=(10, 50),
        xy_block_size=32,
        surface_gate_alpha=0.2,
        device_str="cpu",
    )
    assert summary["roi_shape_zyx"] == [40, 50, 50]
    assert summary["processed_tiles"] > 0

    pred_out = zarr.open(str(out_zarr / "0"), mode="r")[:]
    assert pred_out.shape == (40, 50, 50)
    assert pred_out.dtype == np.uint8
    assert pred_out.max() > 0
