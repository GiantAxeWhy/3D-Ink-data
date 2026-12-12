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
from ink3d.dinovol.dense_head import PointDenseHead
from ink3d.dinovol.loader import normalize_crop_for_dinovol
from ink3d.infer import run_volume_inference
from ink3d.losses import Ink3DMultiTaskLoss, calibrate_ink_targets
from ink3d.models.dinovol_unet3d import DinovolInkConfig, DinovolInkUNet3D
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


def test_label_calibration_and_dinovol_dense_head_3skip_and_4skip() -> None:
    # 1. Verify label-smoothing floor de-calibration
    raw = torch.tensor([0.0, 0.13, 0.25, 0.45, 0.70, 0.94, 1.0])
    cal, w = calibrate_ink_targets(raw, low_floor=0.28, high_ceil=0.62, mid_weight=0.15)
    assert cal[0] == 0.0 and cal[1] == 0.0 and cal[2] == 0.0  # floor -> exact 0
    assert cal[4] == 1.0 and cal[5] == 1.0 and cal[6] == 1.0  # confident ink -> exact 1
    assert 0.4 < float(cal[3]) < 0.6 and float(w[3]) == pytest.approx(0.15)
    assert float(w[1]) == 1.0 and float(w[5]) == 1.0

    # 2. Verify both robust (IQR) and robust_mad (vc_reader exact) normalizations
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    n_iqr = normalize_crop_for_dinovol(arr, scheme="robust")
    n_mad = normalize_crop_for_dinovol(arr, scheme="robust_mad")
    assert np.isfinite(n_iqr).all() and np.isfinite(n_mad).all()

    # 3. Verify DinovolInkUNet3D + PointDenseHead for BOTH 3-skip (640k v3) & 4-skip (305k v2)
    class _DummyDownProj(torch.nn.Module):
        def __init__(self, skips: tuple[int, ...]) -> None:
            super().__init__()
            self.skip_channels = skips

    class _DummyBackbone(torch.nn.Module):
        def __init__(self, embed_dim: int, skips: tuple[int, ...]) -> None:
            super().__init__()
            self.embed_dim = embed_dim
            self.patch_size = (8, 8, 8)
            self.down_projection = _DummyDownProj(skips)
            self.return_embed_skips = True

        def forward_features(self, x: torch.Tensor, masks=None, view_kind: str = "global"):
            B, _, D, H, W = x.shape
            gd, gh, gw = D // 8, H // 8, W // 8
            toks = torch.randn(B, gd * gh * gw, self.embed_dim, device=x.device, dtype=x.dtype)
            sks = [
                torch.randn(B, ch, D // (2 ** i), H // (2 ** i), W // (2 ** i), device=x.device, dtype=x.dtype)
                for i, ch in enumerate(self.down_projection.skip_channels)
            ]
            return {"x_norm_patchtokens": toks, "embed_skips": sks}

    for embed_dim, skips in [(64, (8, 16, 32)), (64, (8, 16, 32, 48))]:
        bb = _DummyBackbone(embed_dim, skips)
        dh = PointDenseHead(token_dim=embed_dim, skip_channels=skips, hidden_dim=32, out_dim=16, ink_dim=8, fpn_dim=16)
        cfg = DinovolInkConfig(
            dinovol_model_config={},
            decoder_channels=(32, 24, 16, 8),
            crop_size=(32, 32, 32),
            grad_checkpoint=False,
            dense_head_config=dh.config_dict(),
            dense_head_z_chunk=8,
        )
        model = DinovolInkUNet3D(cfg, backbone=bb, dense_head=dh)
        out = model(torch.randn(1, 1, 32, 32, 32))
        assert out["ink_logits"].shape == (1, 1, 32, 32, 32)
        assert out["surface_logits"].shape == (1, 1, 32, 32, 32)
        (out["ink_logits"].mean() + out["surface_logits"].mean()).backward()


def test_infer_tta_modes_1_4_8() -> None:
    from ink3d.infer import predict_single_crop

    class _EquivariantModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            # Pointwise voxel function is strictly equivariant under all 8 Z2^3 reflections
            return {"ink_logits": x * 0.5, "surface_logits": x * 0.25}

    rng = np.random.default_rng(19)
    crop = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    m = _EquivariantModel()
    p1 = predict_single_crop(m, crop, torch.device("cpu"), amp_enabled=False, tta_mode=1, surface_gate_alpha=0.2)
    p4 = predict_single_crop(m, crop, torch.device("cpu"), amp_enabled=False, tta_mode=4, surface_gate_alpha=0.2)
    p8 = predict_single_crop(m, crop, torch.device("cpu"), amp_enabled=False, tta_mode=8, surface_gate_alpha=0.2)
    assert np.allclose(p1, p4, atol=1e-5)
    assert np.allclose(p1, p8, atol=1e-5)
    with pytest.raises(ValueError):
        predict_single_crop(m, crop, torch.device("cpu"), amp_enabled=False, tta_mode=3)


def test_round5_tversky_edge_loss_and_warmstart_best_sharp(tmp_path: Path) -> None:
    # 1. Verify asymmetric Tversky (alpha=0.65 > beta=0.35) penalizes FP blobs harder than FN misses,
    #    and edge_grad_weight > 0 penalizes blurred transitions while vanishing on exact targets.
    mask = torch.ones(1, 1, 8, 8, 8)
    target = torch.zeros(1, 1, 8, 8, 8)
    target[:, :, 2:6, 2:6, 2:6] = 1.0

    # Symmetric vs asymmetric Tversky on FP-heavy vs FN-heavy predictions
    fp_logits = torch.where(target > 0.5, torch.full_like(target, 4.0), torch.full_like(target, -1.0))
    fp_logits[:, :, 0:2, 0:2, 0:2] = 4.0  # 8 false-positive voxels
    fn_logits = torch.where(target > 0.5, torch.full_like(target, 4.0), torch.full_like(target, -4.0))
    fn_logits[:, :, 2:4, 2:4, 2:4] = -4.0  # 8 false-negative voxels
    fp_logits.requires_grad_(True)

    loss_r5 = Ink3DMultiTaskLoss(
        pos_weight=1.35,
        tversky_alpha=0.65,
        tversky_beta=0.35,
        edge_grad_weight=0.35,
        low_floor=0.30,
        high_ceil=0.68,
        calibrate_targets=True,
    )
    tot_fp, m_fp = loss_r5({"ink_logits": fp_logits}, target, mask)
    tot_fp.backward()
    assert fp_logits.grad is not None and torch.isfinite(fp_logits.grad).all()
    assert m_fp["edge_grad"] > 0.0

    _, m_fn = loss_r5({"ink_logits": fn_logits}, target, mask)
    assert m_fp["ink_dice"] > m_fn["ink_dice"]

    exact_logits = torch.where(target > 0.5, torch.full_like(target, 12.0), torch.full_like(target, -12.0))
    _, m_exact = loss_r5({"ink_logits": exact_logits}, target, mask)
    assert m_exact["edge_grad"] < 1e-4

    # 2. Verify reset_optimizer=True EMA warm-start + best_sharp.pt saving
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(77)
    for i, scroll_id in enumerate(("PHerc0139", "PHerc0814")):
        ct = rng.integers(20, 240, size=(32, 32, 32), dtype=np.uint8)
        surf = np.zeros((32, 32, 32), dtype=np.uint8)
        surf[:, 15:18, :] = 255
        ink = np.zeros((32, 32, 32), dtype=np.uint8)
        ink[8:24, 15:18, 8:24] = 255
        m_u8 = np.zeros((32, 32, 32), dtype=np.uint8)
        m_u8[:, 15:18, :] = 255
        off = np.zeros((32, 32, 32), dtype=np.uint8)
        off[:, 10:12, :] = 1
        np.savez_compressed(
            shards_dir / f"{scroll_id}_vol0_seg0_z{i*32}_y0_x0_c32.npz",
            ct=ct, ink_target=ink, ink_mask=m_u8, surface_target=surf,
            offsheet_neg_mask=off, pixel_size_um=np.float32(9.362),
        )

    r4_dir = tmp_path / "r4"
    r4_best = train_model(
        shards_dir=shards_dir, out_dir=r4_dir, val_scrolls=["PHerc0814"],
        crop_size=32, base_channels=8, epochs=1, batch_size=1, grad_accum=1,
        num_workers=0, use_amp=False, device_str="cpu",
    )
    r5_dir = tmp_path / "r5"
    r5_best = train_model(
        shards_dir=shards_dir, out_dir=r5_dir, val_scrolls=["PHerc0814"],
        crop_size=32, base_channels=8, resume_path=r4_best, reset_optimizer=True,
        epochs=1, batch_size=1, grad_accum=1, num_workers=0, use_amp=False,
        loss_kwargs={"tversky_alpha": 0.65, "tversky_beta": 0.35, "edge_grad_weight": 0.35},
        device_str="cpu",
    )
    assert r5_best.exists()
    assert (r5_dir / "best_sharp.pt").exists()
    hist = json.loads((r5_dir / "train_history.json").read_text(encoding="utf-8"))
    assert len(hist) == 1 and hist[0]["epoch"] == 1 and "val_sharp_score" in hist[0]


def test_fixed_weight_multi_checkpoint_ensemble_inference(tmp_path: Path) -> None:
    from ink3d.infer import predict_single_crop_ensemble

    class _ConstModel(torch.nn.Module):
        def __init__(self, logit_val: float) -> None:
            super().__init__()
            self.logit_val = logit_val

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"ink_logits": torch.full_like(x, self.logit_val)}

    rng = np.random.default_rng(29)
    crop = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    m_lo = _ConstModel(-2.0)  # sigmoid(-2) ~ 0.11920292
    m_hi = _ConstModel(2.0)   # sigmoid(2)  ~ 0.88079708
    pred = predict_single_crop_ensemble(
        [(m_lo, "robust"), (m_hi, "percentile")],
        crop,
        torch.device("cpu"),
        weights=[0.25, 0.75],
        amp_enabled=False,
        tta_mode=4,
    )
    expected = 0.25 * float(torch.sigmoid(torch.tensor(-2.0))) + 0.75 * float(torch.sigmoid(torch.tensor(2.0)))
    assert np.allclose(pred, expected, atol=1e-5)

    with pytest.raises(ValueError):
        predict_single_crop_ensemble([(m_lo, "robust")], crop, torch.device("cpu"), weights=[0.5, 0.5], amp_enabled=False)

    # End-to-end 2-checkpoint run_volume_inference on a tiny local OME-Zarr
    cfg = ModelConfig(base_channels=4, predict_surface=True, grad_checkpoint=False)
    ckpts = []
    for idx in range(2):
        torch.manual_seed(idx + 10)
        m = InkSurfaceResUNet3D(cfg)
        p = tmp_path / f"m{idx}.pt"
        torch.save(
            {
                "arch": "resunet3d",
                "normalization_scheme": "percentile",
                "crop_size": 32,
                "model_config": cfg.to_dict(),
                "model": m.state_dict(),
                "ema_model": m.state_dict(),
            },
            p,
        )
        ckpts.append(p)

    in_zarr = tmp_path / "in_ens.zarr"
    root = zarr.open_group(str(in_zarr), mode="w")
    if hasattr(root, "create_array"):
        vol_arr = root.create_array("0", shape=(32, 32, 32), chunks=(32, 32, 32), dtype="uint8", overwrite=True)
    else:
        vol_arr = root.create_dataset("0", shape=(32, 32, 32), chunks=(32, 32, 32), dtype="uint8")
    vol_arr[:] = rng.integers(10, 220, size=(32, 32, 32), dtype=np.uint8)

    out_zarr = tmp_path / "out_ens.zarr"
    summary = run_volume_inference(
        input_zarr=in_zarr,
        checkpoint_path=ckpts,
        output_zarr=out_zarr,
        ensemble_weights=[0.6, 0.4],
        pixel_size_um=9.362,
        crop_size=32,
        overlap=0.25,
        tta_mode=1,
        surface_gate_alpha=0.2,
        device_str="cpu",
    )
    assert len(summary["checkpoints"]) == 2
    assert summary["ensemble_weights"] == pytest.approx([0.6, 0.4])
    out_vol = zarr.open(str(out_zarr / "0"), mode="r")[:]
    assert out_vol.shape == (32, 32, 32) and out_vol.dtype == np.uint8 and out_vol.max() > 0


def test_round7_projection_center_hole_fix_and_supervision_mask() -> None:
    # Regression test: flat sheet at ODD integer z=9.0 where old np.linspace(-1.5, 1.5, 4) skipped z=9!
    H_ink, W_ink = 32, 32
    scale = 0.25
    gy = np.arange(0, 9, dtype=np.float32)
    gx = np.arange(0, 9, dtype=np.float32)
    vv, uu = np.meshgrid(gy / scale, gx / scale, indexing="ij")
    surf_z = np.full_like(vv, 9.0, dtype=np.float32)
    surf_y = 8.0 + vv
    surf_x = 8.0 + uu

    surface = TifXYZSurface(
        x=surf_x.astype(np.float32),
        y=surf_y.astype(np.float32),
        z=surf_z.astype(np.float32),
        valid=np.ones_like(surf_x, dtype=bool),
        scale_y=scale,
        scale_x=scale,
        bbox_xyz=((8.0, 8.0, 9.0), (40.0, 40.0, 9.0)),
        meta={"scale": [scale, scale]},
    )

    ink_2d = np.zeros((H_ink, W_ink), dtype=np.uint8)
    ink_2d[8:24, 8:24] = 255
    # Only supervise left half (u < 16); right half is unannotated papyrus
    sup_2d = np.zeros((H_ink, W_ink), dtype=bool)
    sup_2d[:, :16] = True

    for half_slab in (1.0, 1.5):
        proj = project_2d_ink_to_3d_crop(
            surface,
            ink_2d,
            crop_origin_zyx=(0, 0, 0),
            crop_shape_zyx=(24, 48, 48),
            supervision_mask_2d=sup_2d,
            ink_slab_half_voxels=half_slab,
        )
        # Center plane z=9 MUST be densely supervised (zero center hole!)
        assert (proj.ink_mask[9, :, :24] >= 0.9).sum() > 200
        # Unannotated right half (x >= 26) must NEVER get on-sheet ink supervision, yet surface_target IS populated!
        assert (proj.ink_mask[9, :, 27:38] >= 0.9).sum() == 0
        assert (proj.surface_target[9, :, 27:38] > 0.5).sum() > 150


def test_round7_validity_aware_normals_near_mesh_holes() -> None:
    from ink3d.tifxyz_projector import compute_grid_normals

    gy = np.arange(0, 10, dtype=np.float32)
    gx = np.arange(0, 10, dtype=np.float32)
    vv, uu = np.meshgrid(gy * 4.0, gx * 4.0, indexing="ij")
    sx = uu.copy()
    sz = vv.copy()
    sy = np.full_like(sx, 32.0)
    valid = np.ones_like(sx, dtype=bool)
    # Plant a realistic tifxyz tear/hole on columns >= 6 filled with (0, 0, 0)
    valid[:, 6:] = False
    sx[:, 6:] = 0.0
    sy[:, 6:] = 0.0
    sz[:, 6:] = 0.0

    surface = TifXYZSurface(
        x=sx, y=sy, z=sz, valid=valid, scale_y=0.25, scale_x=0.25,
        bbox_xyz=((0.0, 32.0, 0.0), (20.0, 32.0, 36.0)), meta={"scale": [0.25, 0.25]},
    )
    nx, ny, nz = compute_grid_normals(surface)
    # Right at the tear boundary col=5, normal MUST still be strictly vertical (|ny|==1, nx==nz==0)
    assert np.all(np.abs(ny[1:-1, 5]) > 0.999)
    assert np.all(np.abs(nx[1:-1, 5]) < 1e-4)
    assert np.all(np.abs(nz[1:-1, 5]) < 1e-4)
    assert np.all(ny[:, 6:] == 0.0)


def test_round7_exact_tie_aware_roc_auc_and_step_ap() -> None:
    from ink3d.train import fast_pr_auc, fast_roc_auc

    # 1. All-tied scores MUST yield exact 0.5 ROC-AUC and base-rate 0.5 AP
    yt = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    ys_tied = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    assert fast_roc_auc(yt, ys_tied) == pytest.approx(0.5, abs=1e-6)
    assert fast_pr_auc(yt, ys_tied) == pytest.approx(0.5, abs=1e-6)

    # 2. Partial ties: [0.9 -> 1], [0.5 -> {0, 1}], [0.1 -> 0]
    ys_partial = np.array([0.9, 0.5, 0.5, 0.1], dtype=np.float32)
    assert fast_roc_auc(yt, ys_partial) == pytest.approx(0.875, abs=1e-6)
    assert fast_pr_auc(yt, ys_partial) == pytest.approx(0.5 * 1.0 + 0.5 * (2.0 / 3.0), abs=1e-6)


def test_round7_per_example_loss_normalization_curated_and_hard_neg() -> None:
    loss_fn = Ink3DMultiTaskLoss(
        pos_weight=1.0, focal_gamma=0.0, tversky_alpha=0.60, tversky_beta=0.40,
        edge_grad_weight=0.0, calibrate_targets=True, low_floor=0.28, high_ceil=0.64,
    )
    # Sample 0: 512 supervised voxels; Sample 1: only 8 supervised voxels (64x denser vs sparser!)
    logits = torch.zeros(2, 1, 8, 8, 8, requires_grad=True)
    target = torch.zeros(2, 1, 8, 8, 8)
    mask = torch.zeros(2, 1, 8, 8, 8)
    mask[0] = 1.0
    target[0, :, :4, :, :] = 1.0
    mask[1, :, :2, :2, :2] = 1.0
    target[1, :, :1, :2, :2] = 1.0
    with torch.no_grad():
        logits[0].fill_(0.0)
        logits[1].fill_(3.0)  # deliberately higher error on sample 1

    tot_batch, _ = loss_fn({"ink_logits": logits}, target, mask)
    tot_0, _ = loss_fn({"ink_logits": logits[0:1]}, target[0:1], mask[0:1])
    tot_1, _ = loss_fn({"ink_logits": logits[1:2]}, target[1:2], mask[1:2])
    assert float(tot_batch.detach()) == pytest.approx(0.5 * (float(tot_0.detach()) + float(tot_1.detach())), rel=1e-4)

    # Pure negative hard-negative cube: Tversky must be 0.0 (no saturation), BCE finite & non-zero
    neg_logits = torch.full((1, 1, 8, 8, 8), -1.0, requires_grad=True)
    neg_target = torch.zeros(1, 1, 8, 8, 8)
    neg_mask = torch.ones(1, 1, 8, 8, 8)
    tot_neg, m_neg = loss_fn({"ink_logits": neg_logits}, neg_target, neg_mask)
    tot_neg.backward()
    assert m_neg["ink_dice"] == pytest.approx(0.0, abs=1e-6)
    assert m_neg["ink_bce"] > 0.0
    assert neg_logits.grad is not None and torch.isfinite(neg_logits.grad).all()

    # is_curated=True bypasses teacher calibration floor/mid-weight
    mid_logits = torch.zeros(1, 1, 4, 4, 4)
    mid_target = torch.full((1, 1, 4, 4, 4), 0.25)  # below low_floor=0.28 -> calibrated to 0.0 unless curated
    mid_mask = torch.ones(1, 1, 4, 4, 4)
    _, m_soft = loss_fn({"ink_logits": mid_logits}, mid_target, mid_mask, is_curated=torch.tensor([False]))
    _, m_cur = loss_fn({"ink_logits": mid_logits}, mid_target, mid_mask, is_curated=torch.tensor([True]))
    # At logits=0, BCE(0, y) is ln(2) for any y when pw=1, so test with logits=+2 where target=0 vs target=0.25 differ!
    pos_logits = torch.full((1, 1, 4, 4, 4), 2.0)
    _, m_soft2 = loss_fn({"ink_logits": pos_logits}, mid_target, mid_mask, is_curated=torch.tensor([False]))
    _, m_cur2 = loss_fn({"ink_logits": pos_logits}, mid_target, mid_mask, is_curated=torch.tensor([True]))
    assert m_soft2["ink_bce"] > m_cur2["ink_bce"] + 0.1


def test_round7_frozen_backbone_prefix_stays_eval_during_partial_unfreeze() -> None:
    class _DummyStage(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv3d(4, 4, 1)

    class _DummyDownProj(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.skip_channels = (8, 16, 32)
            self.stages = torch.nn.ModuleList([_DummyStage() for _ in range(4)])

    class _DummyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(64, 64)

    class _DummyBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_dim = 64
            self.patch_size = (8, 8, 8)
            self.down_projection = _DummyDownProj()
            self.blocks = torch.nn.ModuleList([_DummyBlock() for _ in range(4)])
            self.rope_embed = torch.nn.Linear(3, 3)
            self.norm = torch.nn.LayerNorm(64)
            self.return_embed_skips = True

    cfg = DinovolInkConfig(dinovol_model_config={}, decoder_channels=(32, 24, 16, 8), crop_size=(32, 32, 32), grad_checkpoint=False)
    bb = _DummyBackbone()
    model = DinovolInkUNet3D(cfg, backbone=bb)
    model.set_backbone_trainable(freeze_all=True, unfreeze_last_blocks=2)
    model.train()

    assert model.backbone.rope_embed.training is False
    assert model.backbone.blocks[0].training is False
    assert model.backbone.blocks[1].training is False
    assert model.backbone.blocks[2].training is True
    assert model.backbone.blocks[3].training is True
    assert model.backbone.down_projection.stages[0].training is False
    assert model.backbone.down_projection.stages[1].training is False
    assert model.backbone.down_projection.stages[2].training is True
    assert model.backbone.down_projection.stages[3].training is True


def test_round7_dataset_rng_explicit_surf_mask_and_strict_ledger(tmp_path: Path) -> None:
    from ink3d.train import ShardCubeDataset

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(5)
    regions = []
    for i, sid in enumerate(("PHerc0139", "PHerc0814")):
        ct = rng.integers(20, 240, size=(32, 32, 32), dtype=np.uint8)
        surf = np.zeros((32, 32, 32), dtype=np.uint8)
        surf[:, 15:17, :] = 255
        surf_m = np.full((32, 32, 32), 255, dtype=np.uint8)  # explicit full surface mask even though surf < 8%!
        ink = np.zeros((32, 32, 32), dtype=np.uint8)
        ink[8:24, 15:17, 8:24] = 255
        mask = np.zeros((32, 32, 32), dtype=np.uint8)
        mask[:, 15:17, :] = 255
        off = np.zeros((32, 32, 32), dtype=np.uint8)
        fname = f"{sid}_v0_s0_z{i*32}_y0_x0_c32.npz"
        np.savez_compressed(
            shards_dir / fname, ct=ct, ink_target=ink, ink_mask=mask,
            surface_target=surf, surface_mask=surf_m, offsheet_neg_mask=off,
            is_curated=np.bool_(True), pixel_size_um=np.float32(9.362),
        )
        regions.append({
            "cube_id": fname[:-4], "scroll_id": sid, "volume_id": "v0",
            "domain": "native_9.36um_curated" if sid == "PHerc0139" else "val_native_9.36um",
            "z0": i * 32, "z1": (i + 1) * 32, "y0": 0, "y1": 32, "x0": 0, "x1": 32, "pixel_size_um": 9.362,
        })

    ds = ShardCubeDataset([shards_dir / f"{regions[0]['cube_id']}.npz"], crop_size=32, augment=True, seed=99)
    ds.set_epoch(1)
    s1 = ds[0]
    ds.set_epoch(2)
    s2 = ds[0]
    assert bool(s1["is_curated"].item()) is True
    assert float(s1["surface_mask"].mean()) == pytest.approx(1.0)
    assert not torch.equal(s1["ct"], s2["ct"])

    # Strict ledger enforcement: omit second shard from ledger -> train_model MUST refuse!
    bad_ledger = tmp_path / "incomplete_ledger.json"
    bad_ledger.write_text(json.dumps({"regions": [regions[0]]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing from audited ledger"):
        train_model(
            shards_dir=shards_dir, out_dir=tmp_path / "ckpt_fail", ledger_path=bad_ledger,
            val_scrolls=["PHerc0814"], crop_size=32, base_channels=8, epochs=1,
            batch_size=1, grad_accum=1, num_workers=0, use_amp=False, device_str="cpu",
        )


def test_round7_catalog_zero_gp_and_w044_holdout() -> None:
    cat_path = Path(__file__).resolve().parents[1] / "manifests" / "curated_native_v7_catalog.json"
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    reserved_scrolls, _ = load_reserved_rules()
    sources = cat["sources"]
    assert len(sources) == 15
    domains = {s["domain"] for s in sources}
    assert "native_9.36um_curated" in domains
    assert "native_8.64um_consensus" in domains
    assert "val_native_8.64um_blind" in domains
    assert "val_l2_curated" in domains
    w044_splits = []
    for s in sources:
        assert s["scroll_id"] not in reserved_scrolls, f"GP scroll leaked into catalog: {s['scroll_id']}"
        for g in s["paired_segments"]:
            if g["segment_id"] == "20260115000000":
                w044_splits.append((s["scroll_id"], s["volume_id"], g["split"]))
    assert len(w044_splits) == 2
    assert all(sp == "val_transfer" for _, _, sp in w044_splits)


def test_round7_unbiased_depth_profile_and_local_tile_auc() -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_flattened_letters import compute_local_tile_roc_auc, compute_normal_depth_profile

    # 1. Random noise volume -> unbiased same-position contrast must be ~1.0x (not biased 1.25x!)
    rng = np.random.default_rng(42)
    H, W = 128, 128
    noise_vol = rng.integers(0, 256, size=(24, H, W), dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    zz = np.full_like(yy, 12.0)
    ok = np.ones((H, W), dtype=bool)
    nx = np.zeros_like(yy)
    ny = np.zeros_like(yy)
    nz = np.ones_like(yy)
    pos_m = np.zeros((H, W), dtype=bool)
    pos_m[20:108, 20:108] = (xx[20:108, 20:108] % 4) < 2
    neg_m = ok & (~pos_m)

    prof_noise = compute_normal_depth_profile(noise_vol, (0, 0, 0), xx, yy, zz, nx, ny, nz, ok, pos_m, neg_m)
    assert 0.90 <= prof_noise["unbiased_same_pos_contrast"] <= 1.10

    # 2. Sharp recto signal centered strictly at z=12 -> peak_offset=0.0, tight FWHM <= 2.0, contrast > 10x
    sharp_vol = np.full((24, H, W), 5, dtype=np.uint8)
    sharp_vol[12, pos_m] = 240
    sharp_vol[11, pos_m] = 90
    sharp_vol[13, pos_m] = 90
    prof_sharp = compute_normal_depth_profile(sharp_vol, (0, 0, 0), xx, yy, zz, nx, ny, nz, ok, pos_m, neg_m)
    assert prof_sharp["depth_peak_offset_vox"] == pytest.approx(0.0, abs=0.01)
    assert prof_sharp["depth_fwhm_vox"] <= 2.0
    assert prof_sharp["unbiased_same_pos_contrast"] > 10.0

    # 3. Local 64x64 tile ROC-AUC on crisp strokes
    gt = pos_m.astype(np.float32)
    pred = np.where(pos_m, 0.85, 0.10).astype(np.float32)
    l_auc, n_tiles = compute_local_tile_roc_auc(gt, pred, ok, tile_size=64, min_class_px=64)
    assert n_tiles == 4
    assert l_auc == pytest.approx(1.0, abs=1e-6)
