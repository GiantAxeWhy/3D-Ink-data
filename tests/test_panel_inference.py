"""Regression tests for all P0 & P1 fixes from the Post-Round 7 technical audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from ink3d.dinovol.dense_head import PointDenseHead
from ink3d.infer import (
    predict_single_crop_ensemble,
    resolve_roi_tile_starts,
    run_volume_inference,
)
from ink3d.losses import Ink3DMultiTaskLoss
from ink3d.models.dinovol_unet3d import DinovolInkConfig, DinovolInkUNet3D
from ink3d.models.resunet3d import InkSurfaceResUNet3D, ModelConfig
from ink3d.panel_inference import (
    compute_interpolated_fwhm,
    exact_oracle_f1,
    predict_crop_three_member_fields,
    reconstruct_ensemble_field,
    sample_panel_depth_stacks_rolling,
)
from ink3d.tifxyz_projector import (
    TifXYZSurface,
    UVGridMapping,
    project_2d_ink_to_3d_crop,
    sanitize_offsheet_guard,
)
from ink3d.train import QuotaEpochSampler, ShardCubeDataset, train_model


def _make_flat_z_sheet(z_val: float, grid_n: int = 11, scale: float = 0.25, offset_xy: float = 8.0) -> TifXYZSurface:
    gy = np.arange(0, grid_n, dtype=np.float32)
    gx = np.arange(0, grid_n, dtype=np.float32)
    vv, uu = np.meshgrid(gy / scale, gx / scale, indexing="ij")
    sz = np.full_like(vv, z_val, dtype=np.float32)
    sy = offset_xy + vv
    sx = offset_xy + uu
    return TifXYZSurface(
        x=sx, y=sy, z=sz, valid=np.ones_like(sx, dtype=bool),
        scale_y=scale, scale_x=scale,
        bbox_xyz=((offset_xy, offset_xy, z_val), (offset_xy + (grid_n - 1) / scale, offset_xy + (grid_n - 1) / scale, z_val)),
        meta={"scale": [scale, scale]},
    )


def test_p04_neighbor_sheet_protection_eliminates_guard_collision() -> None:
    # Exact adversarial test: parallel inked sheets at z=9 and z=13 (4 vox apart, inside [3.0, 5.5] guard!)
    surf_a = _make_flat_z_sheet(9.0, grid_n=9, scale=0.25, offset_xy=8.0)
    surf_b = _make_flat_z_sheet(13.0, grid_n=9, scale=0.25, offset_xy=8.0)
    ink_full = np.full((32, 32), 255, dtype=np.uint8)

    proj_b = project_2d_ink_to_3d_crop(surf_b, ink_full, (0, 0, 0), (24, 48, 48), ink_slab_half_voxels=1.0)
    proj_a_protected = project_2d_ink_to_3d_crop(
        surf_a,
        ink_full,
        (0, 0, 0),
        (24, 48, 48),
        protected_surface_mask=proj_b.surface_target,
        guard_dilate_iters=1,
        ink_slab_half_voxels=1.0,
    )
    # Zero voxels of Sheet B's ink may remain inside Sheet A's off-sheet negative guard!
    sheet_b_ink = (proj_b.ink_mask >= 0.9) & (proj_b.ink_target >= 0.5)
    assert int(sheet_b_ink.sum()) > 500
    assert int(((proj_a_protected.offsheet_neg_mask > 0) & sheet_b_ink).sum()) == 0

    # Also test post-M7 sanitization explicitly
    raw_cand = np.zeros((24, 48, 48), dtype=np.float32)
    raw_cand[12:15, 10:38, 10:38] = 1.0
    safe, stats = sanitize_offsheet_guard(raw_cand, proj_b.surface_target, dilate_iters=1)
    assert stats["conflict_rejected_voxels"] > 0
    assert int(((safe > 0) & sheet_b_ink).sum()) == 0

    # Completely unsupervised UV map MUST produce ZERO off-sheet guard voxels!
    sup_none = np.zeros((32, 32), dtype=bool)
    proj_unsup = project_2d_ink_to_3d_crop(
        surf_a, ink_full, (0, 0, 0), (24, 48, 48), supervision_mask_2d=sup_none
    )
    assert proj_unsup.supervised_voxels == 0
    assert float(proj_unsup.offsheet_neg_mask.sum()) == 0.0


def test_p05_uv_grid_mapping_downsampling_invariance() -> None:
    # Exact reproduction: 50x50 grid at scale=0.05 with 1000x1000 label (ds=1 vs ds=2 had 3.46-vox shift!)
    surf = _make_flat_z_sheet(12.0, grid_n=50, scale=0.05, offset_xy=10.0)
    ink_full = np.zeros((1000, 1000), dtype=np.uint8)
    ink_full[200:400, 300:500] = 255
    ink_ds2 = ink_full[::2, ::2]

    map_ds1 = UVGridMapping.from_surface_and_shape(surf, 1000, 1000, downsample=1)
    map_ds2 = UVGridMapping.from_surface_and_shape(surf, 1000, 1000, downsample=2)

    # Crop covering [0..24, 150..500, 250..600]
    p1 = project_2d_ink_to_3d_crop(surf, ink_full, (0, 180, 280), (24, 260, 260), uv_mapping=map_ds1, sample_stride_uv=2)
    p2 = project_2d_ink_to_3d_crop(surf, ink_ds2, (0, 180, 280), (24, 260, 260), uv_mapping=map_ds2, sample_stride_uv=1)

    _, _, x1 = np.nonzero((p1.ink_target >= 0.5) & (p1.ink_mask >= 0.9))
    _, _, x2 = np.nonzero((p2.ink_target >= 0.5) & (p2.ink_mask >= 0.9))
    assert x1.size > 1000 and x2.size > 1000
    assert abs(float(x1.mean()) - float(x2.mean())) < 0.5


def test_p06_gaussian_normal_weight_survives_to_loss_gradient() -> None:
    # Homogeneous inked planar sheet at z=9 -> z=9 MUST receive strictly larger gradient than z=8 & z=10!
    surf = _make_flat_z_sheet(9.0, grid_n=9, scale=0.25, offset_xy=8.0)
    ink_full = np.full((32, 32), 255, dtype=np.uint8)
    proj = project_2d_ink_to_3d_crop(surf, ink_full, (0, 0, 0), (20, 48, 48), ink_slab_half_voxels=1.0, normal_sigma=0.85)
    assert proj.ink_loss_weight is not None

    w_center = float(proj.ink_loss_weight[9, 20, 20])
    w_side = float(proj.ink_loss_weight[8, 20, 20])
    assert w_center == pytest.approx(1.0, abs=1e-4)
    assert 0.35 < w_side < 0.65

    # Also verify exact half-voxel translation symmetry: z=9.5 gives equal weight at z=9 & z=10!
    surf_half = _make_flat_z_sheet(9.5, grid_n=9, scale=0.25, offset_xy=8.0)
    proj_half = project_2d_ink_to_3d_crop(surf_half, ink_full, (0, 0, 0), (20, 48, 48), ink_slab_half_voxels=1.0, normal_sigma=0.85)
    assert proj_half.ink_loss_weight is not None
    assert float(proj_half.ink_loss_weight[9, 20, 20]) == pytest.approx(float(proj_half.ink_loss_weight[10, 20, 20]), abs=1e-4)
    assert float(proj_half.ink_loss_weight[9, 20, 20]) > 0.80

    logits = torch.zeros(1, 1, 20, 48, 48, requires_grad=True)
    loss_fn = Ink3DMultiTaskLoss(ink_bce_weight=1.0, ink_dice_weight=0.0, focal_gamma=0.0, pos_weight=1.0, calibrate_targets=False)
    tot, _ = loss_fn(
        {"ink_logits": logits},
        torch.from_numpy(proj.ink_target)[None, None],
        torch.from_numpy(proj.ink_mask)[None, None],
        ink_loss_weight=torch.from_numpy(proj.ink_loss_weight)[None, None],
    )
    tot.backward()
    assert logits.grad is not None
    g_center = abs(float(logits.grad[0, 0, 9, 20, 20]))
    g_side = abs(float(logits.grad[0, 0, 8, 20, 20]))
    assert g_center > g_side * 1.5


def test_p01_nonconstant_cross_model_gate_factorization_exact_parity() -> None:
    # Non-constant spatially varying 3D models tested with 4x TTA for BOTH self and r7 shared gate!
    class _SpatialConvModel(torch.nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            torch.manual_seed(seed)
            self.c_ink = torch.nn.Conv3d(1, 1, kernel_size=3, padding=1)
            self.c_surf = torch.nn.Conv3d(1, 1, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"ink_logits": self.c_ink(x), "surface_logits": self.c_surf(x)}

    m5, m6, m7 = _SpatialConvModel(5), _SpatialConvModel(6), _SpatialConvModel(7)
    models = [(m5, "robust"), (m6, "robust"), (m7, "robust")]
    rng = np.random.default_rng(123)
    crop = rng.integers(10, 240, size=(16, 16, 16), dtype=np.uint8)
    dev = torch.device("cpu")

    fields = predict_crop_three_member_fields(models, crop, dev, amp_enabled=False, tta_mode=4)

    for weights in ((0.55, 0.45, 0.0), (0.495, 0.405, 0.10), (0.0, 0.45, 0.55)):
        for alpha in (0.0, 0.20, 0.50, 1.0):
            # 1. Self-gated parity
            rec_self = reconstruct_ensemble_field(fields, weights, alpha, gate_source="self")
            active = [(m, w) for m, w in zip(models, weights) if w > 0]
            ref_self = predict_single_crop_ensemble(
                [m for m, _ in active], crop, dev,
                weights=[w for _, w in active], amp_enabled=False, tta_mode=4, surface_gate_alpha=alpha,
            )
            assert np.max(np.abs(rec_self - ref_self)) < 1e-5

            # 2. Shared R7 surface-gate parity
            rec_r7 = reconstruct_ensemble_field(fields, weights, alpha, gate_source="r7")
            ref_r7 = predict_single_crop_ensemble(
                models, crop, dev,
                weights=weights, amp_enabled=False, tta_mode=4,
                surface_gate_alpha=alpha, surface_gate_member_index=2,
            )
            assert np.max(np.abs(rec_r7 - ref_r7)) < 1e-5


def test_p02_censored_depth_profile_interpolated_fwhm_and_exact_oracle_f1() -> None:
    offs = [round(-12.0 + 0.5 * k, 2) for k in range(49)]

    # 1. Clean symmetric Gaussian profile with exact known FWHM = 2 * sqrt(2 ln 2) * sigma
    sigma = 2.0
    vals_clean = [float(np.exp(-0.5 * (d / sigma) ** 2)) for d in offs]
    r_clean = compute_interpolated_fwhm(offs, vals_clean)
    assert r_clean["left_censored"] is False and r_clean["right_censored"] is False
    expected_fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma  # ~4.710
    assert r_clean["fwhm_vox"] == pytest.approx(expected_fwhm, abs=0.15)

    # 2. Right-censored profile (never drops below half-height on + side) -> MUST return fwhm_vox=None
    vals_rc = [0.2 if d < 0 else (0.9 if d == 0 else 0.8) for d in offs]
    r_rc = compute_interpolated_fwhm(offs, vals_rc)
    assert r_rc["right_censored"] is True and r_rc["fwhm_vox"] is None

    # 3. Left-censored profile -> MUST return fwhm_vox=None
    vals_lc = [0.85 if d <= 0 else 0.1 for d in offs]
    r_lc = compute_interpolated_fwhm(offs, vals_lc)
    assert r_lc["left_censored"] is True and r_lc["fwhm_vox"] is None

    # 4. Exact distinct-score oracle F1 includes all-positive endpoint
    yt = np.array([1, 1, 0, 0, 1], dtype=np.float32)  # prev = 0.6 -> all_pos F1 = 1.2/1.6 = 0.75
    ys = np.array([0.1, 0.2, 0.9, 0.8, 0.3], dtype=np.float32)  # inverted scores!
    thr, best_f1, all_pos_f1 = exact_oracle_f1(yt, ys)
    assert all_pos_f1 == pytest.approx(0.75, abs=1e-6)
    assert best_f1 >= all_pos_f1 - 1e-6


def test_p03_global_lattice_and_centered_thin_axis_consistency(tmp_path: Path) -> None:
    # 1. Centered thin axis (PHerc0814 Y=[3722, 3859) len 137 < 192 -> midpoint 3790 -> start 3694!)
    c_starts = resolve_roi_tile_starts(10000, 3722, 3859, crop_size=192, stride=96, tile_mode="centered")
    assert c_starts == [3694]

    # 2. Global lattice ROI inference MUST be bit-identical to whole-volume inference at identical physical voxels!
    rng = np.random.default_rng(7)
    cfg = ModelConfig(base_channels=4, predict_surface=True, grad_checkpoint=False)
    torch.manual_seed(11)
    m = InkSurfaceResUNet3D(cfg)
    ckpt = tmp_path / "m.pt"
    torch.save(
        {"arch": "resunet3d", "normalization_scheme": "percentile", "crop_size": 32,
         "model_config": cfg.to_dict(), "model": m.state_dict(), "ema_model": m.state_dict()},
        ckpt,
    )
    in_zarr = tmp_path / "vol.zarr"
    root = zarr.open_group(str(in_zarr), mode="w")
    arr = root.create_array("0", shape=(64, 56, 56), chunks=(32, 32, 32), dtype="uint8", overwrite=True) if hasattr(root, "create_array") else root.create_dataset("0", shape=(64, 56, 56), chunks=(32, 32, 32), dtype="uint8")
    arr[:] = rng.integers(15, 240, size=(64, 56, 56), dtype=np.uint8)

    full_out = tmp_path / "full.zarr"
    roi_out = tmp_path / "roi.zarr"
    run_volume_inference(in_zarr, ckpt, full_out, crop_size=32, overlap=0.5, tile_mode="global_lattice", device_str="cpu")
    run_volume_inference(
        in_zarr, ckpt, roi_out, crop_size=32, overlap=0.5, tile_mode="global_lattice",
        z_range=(12, 52), y_range=(10, 44), x_range=(10, 44), device_str="cpu",
    )
    v_full = zarr.open(str(full_out / "0"), mode="r")[12:52, 10:44, 10:44]
    v_roi = zarr.open(str(roi_out / "0"), mode="r")[:]
    assert np.array_equal(v_full, v_roi)


def test_p11_direct_recto_loss_and_3d_aug_coordinate_equivariance(tmp_path: Path) -> None:
    # Build a synthetic shard whose CT voxel value at every point encodes a smooth spatial function,
    # then verify that ShardCubeDataset's random flips + rot90 preserve exact grid_sample values!
    S = 32
    zz, yy, xx = np.meshgrid(np.arange(S), np.arange(S), np.arange(S), indexing="ij")
    # Smooth linear field so trilinear interpolation is exact everywhere
    ct_u8 = np.clip((3 * zz + 2 * yy + xx) + 10, 10, 250).astype(np.uint8)
    surf = np.zeros((S, S, S), dtype=np.uint8)
    surf[16, :, :] = 255
    ink = np.zeros((S, S, S), dtype=np.uint8)
    ink[16, 8:24, 8:24] = 255
    mask = surf.copy()
    off = np.zeros((S, S, S), dtype=np.uint8)
    off[11, :, :] = 1
    off[21, :, :] = 1

    uv_zyx = np.array([[16.0, 10.3, 12.7], [16.0, 20.4, 18.2], [16.0, 14.1, 6.5], [16.0, 26.2, 24.8]], dtype=np.float32)
    uv_nrm = np.array([[1.0, 0.0, 0.0]] * 4, dtype=np.float32)
    uv_tgt = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    uv_tid = np.array([0, 0, 0, 0], dtype=np.int32)

    shard = tmp_path / "PHerc0139_v0_s0_z0_y0_x0_c32.npz"
    np.savez_compressed(
        shard, ct=ct_u8, ink_target=ink, ink_mask=mask, surface_target=surf,
        surface_mask=mask, offsheet_neg_mask=off, is_curated=np.bool_(True),
        uv_zyx=uv_zyx, uv_normals_zyx=uv_nrm, uv_ink_target=uv_tgt, uv_tile_id=uv_tid,
    )

    # Check direct recto loss forward + backward with finite non-zero gradients
    ds = ShardCubeDataset([shard], crop_size=32, normalization_scheme="percentile", augment=True, seed=123, max_uv_samples=8)
    sample = ds[0]
    logits = torch.randn(1, 1, S, S, S, requires_grad=True)
    loss_fn = Ink3DMultiTaskLoss(
        uv_proj_bce_weight=0.5, uv_local_rank_weight=0.25, uv_depth_margin_weight=0.20,
    )
    uv_batch = {
        k: sample[k].unsqueeze(0)
        for k in ("uv_zyx", "uv_normals_zyx", "uv_ink_target", "uv_tile_id", "uv_valid")
    }
    tot, m = loss_fn(
        {"ink_logits": logits},
        sample["ink_target"].unsqueeze(0),
        sample["ink_mask"].unsqueeze(0),
        offsheet_neg_mask=sample["offsheet_neg_mask"].unsqueeze(0),
        is_curated=sample["is_curated"].unsqueeze(0),
        uv_batch=uv_batch,
    )
    tot.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert m["uv_proj_bce"] > 0.0 and m["uv_local_rank"] > 0.0 and m["uv_depth_margin"] > 0.0

    # Verify exact coordinate equivariance of Ink3DMultiTaskLoss._sample_3d_logits_at_zyx under flips + rot90!
    vol_t = torch.from_numpy(ct_u8.astype(np.float32))[None, None]
    orig_vals = Ink3DMultiTaskLoss._sample_3d_logits_at_zyx(vol_t, torch.from_numpy(uv_zyx)[None])
    for plane in ((0, 1), (0, 2), (1, 2)):
        for k in (1, 2, 3):
            v_rot = torch.from_numpy(np.ascontiguousarray(np.rot90(ct_u8.astype(np.float32), k=k, axes=plane)))[None, None]
            c = uv_zyx.copy()
            a, b = plane
            for _ in range(k):
                ca, cb = c[:, a].copy(), c[:, b].copy()
                c[:, a] = float(S - 1) - cb
                c[:, b] = ca
            rot_vals = Ink3DMultiTaskLoss._sample_3d_logits_at_zyx(v_rot, torch.from_numpy(c)[None])
            assert torch.allclose(orig_vals, rot_vals, atol=1e-4)


def test_p12_quota_sampler_unique_draws_and_bidirectional_ledger(tmp_path: Path) -> None:
    # 1. QuotaEpochSampler exhausts unique items before repeating and enforces scroll cap
    domains = ["dom_a"] * 10 + ["dom_b"] * 10
    scrolls = ["sc_1"] * 10 + ["sc_2"] * 10
    sampler = QuotaEpochSampler(domains, scrolls, {"dom_a": 1.0, "dom_b": 1.0}, num_samples=20, max_scroll_share=0.50, seed=7)
    draws = list(iter(sampler))
    assert len(draws) == 20 and len(set(draws)) == 20  # 100% unique coverage!

    # 2. Repeated draw of same shard within same epoch yields DISTINCT augmentation via draw_id
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(1)
    ct = rng.integers(20, 240, size=(32, 32, 32), dtype=np.uint8)
    z = np.zeros((32, 32, 32), dtype=np.uint8)
    z[:, 15:17, :] = 255
    p0 = shards_dir / "PHerc0139_v0_s0_z0_y0_x0_c32.npz"
    p1 = shards_dir / "PHerc0814_v0_s0_z32_y0_x0_c32.npz"
    for p in (p0, p1):
        np.savez_compressed(p, ct=ct, ink_target=z, ink_mask=z, surface_target=z, offsheet_neg_mask=np.zeros_like(z))

    ds = ShardCubeDataset([p0], crop_size=32, augment=True, seed=42)
    ds.set_epoch(1)
    d1 = ds[0]["ct"]
    d2 = ds[0]["ct"]
    assert not torch.equal(d1, d2)

    # 3. Bidirectional ledger check: extra ghost entry in ledger missing from disk MUST fail closed!
    ghost_ledger = tmp_path / "ghost.json"
    ghost_ledger.write_text(
        json.dumps({"regions": [
            {"cube_id": p0.stem, "scroll_id": "PHerc0139", "volume_id": "v0", "z0": 0, "z1": 32, "y0": 0, "y1": 32, "x0": 0, "x1": 32, "pixel_size_um": 9.362},
            {"cube_id": p1.stem, "scroll_id": "PHerc0814", "volume_id": "v0", "z0": 32, "z1": 64, "y0": 0, "y1": 32, "x0": 0, "x1": 32, "pixel_size_um": 9.362},
            {"cube_id": "PHerc0139_v0_s0_z999_y0_x0_c32", "scroll_id": "PHerc0139", "volume_id": "v0", "z0": 999, "z1": 1031, "y0": 0, "y1": 32, "x0": 0, "x1": 32, "pixel_size_um": 9.362},
        ]}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="missing from"):
        train_model(
            shards_dir=shards_dir, out_dir=tmp_path / "out", ledger_path=ghost_ledger,
            val_scrolls=["PHerc0814"], crop_size=32, base_channels=4, epochs=1,
            batch_size=1, grad_accum=1, num_workers=0, use_amp=False, device_str="cpu",
        )


def test_p03_dinovol_return_diagnostics_and_rolling_panel_sampling() -> None:
    class _DummyDownProj(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.skip_channels = (8, 16, 32)

    class _DummyBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_dim = 64
            self.patch_size = (8, 8, 8)
            self.down_projection = _DummyDownProj()
            self.return_embed_skips = True

        def forward_features(self, x: torch.Tensor, masks=None, view_kind: str = "global"):
            B, _, D, H, W = x.shape
            gd, gh, gw = D // 8, H // 8, W // 8
            toks = torch.randn(B, gd * gh * gw, 64, device=x.device, dtype=x.dtype)
            sks = [torch.randn(B, ch, D // (2 ** i), H // (2 ** i), W // (2 ** i)) for i, ch in enumerate((8, 16, 32))]
            return {"x_norm_patchtokens": toks, "embed_skips": sks}

    bb = _DummyBackbone()
    dh = PointDenseHead(token_dim=64, skip_channels=(8, 16, 32), hidden_dim=32, out_dim=16, ink_dim=8, fpn_dim=16)
    cfg = DinovolInkConfig(dinovol_model_config={}, decoder_channels=(32, 24, 16, 8), crop_size=(32, 32, 32), grad_checkpoint=False, dense_head_config=dh.config_dict(), dense_head_z_chunk=8)
    model = DinovolInkUNet3D(cfg, backbone=bb, dense_head=dh).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 1, 32, 32, 32), return_diagnostics=True)
    assert "decoder_logits" in out and "shortcut_logits" in out
    assert torch.allclose(out["decoder_logits"] + out["shortcut_logits"], out["ink_logits"], atol=1e-5)

    # Verify rolling Z-slab sampling across multiple Z tiles runs cleanly and matches constant models exactly!
    class _ConstPairModel(torch.nn.Module):
        def __init__(self, ink_l: float, surf_l: float) -> None:
            super().__init__()
            self.ink_l = ink_l
            self.surf_l = surf_l

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"ink_logits": torch.full_like(x, self.ink_l), "surface_logits": torch.full_like(x, self.surf_l)}

    ct_vol = np.full((56, 40, 40), 120, dtype=np.uint8)
    models = [(_ConstPairModel(0.0, 0.0), "percentile"), (_ConstPairModel(1.0, 0.0), "percentile"), (_ConstPairModel(-1.0, 2.0), "percentile")]
    yy, xx = np.meshgrid(np.linspace(8, 30, 16, dtype=np.float32), np.linspace(8, 30, 16, dtype=np.float32), indexing="ij")
    zz = np.full_like(yy, 28.0)
    ok = np.ones_like(yy, dtype=bool)
    stacks, valid_all, timing = sample_panel_depth_stacks_rolling(
        ct_vol, models, xx, yy, zz, np.zeros_like(yy), np.zeros_like(yy), np.ones_like(yy), ok,
        roi_start_zyx=(0, 0, 0), roi_end_zyx=(56, 40, 40),
        crop_size=32, overlap=0.5, tta_mode=1, tile_mode="centered",
        offsets=[-4.5, 0.0, 4.5], device=torch.device("cpu"), amp_enabled=False,
    )
    assert timing["processed_tiles"] > 1
    assert np.all(valid_all)
    p_i5 = float(torch.sigmoid(torch.tensor(0.0)))
    p_s7 = float(torch.sigmoid(torch.tensor(2.0)))
    assert np.allclose(stacks["A5"], p_i5, atol=1e-4)
    assert np.allclose(stacks["B57"], p_i5 * p_s7, atol=1e-4)


def test_submission_runner_config_and_sha256_verification(tmp_path: Path) -> None:
    """Verify frozen official submission runner weights, <= 2.5 mm compliance, and fail-closed SHA-256."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_submission_infer",
        Path(__file__).resolve().parents[1] / "scripts" / "run_submission_infer.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(mod.SUBMISSION_MODELS) == 3
    assert abs(sum(float(m["weight"]) for m in mod.SUBMISSION_MODELS) - 1.0) < 1e-6
    assert mod.FROZEN_CROP_SIZE == 192
    assert mod.FROZEN_TILE_MODE == "centered"

    from ink3d.compliance import validate_crop_physical_size

    for px in (8.640, 9.362, 9.612):
        phys = validate_crop_physical_size((mod.FROZEN_CROP_SIZE,) * 3, px)
        assert phys["max_mm"] <= 2.5

    # Missing file without download must fail closed
    with pytest.raises(FileNotFoundError):
        mod.ensure_submission_weights(tmp_path / "empty_weights", download_missing=False)

    # Corrupted file must fail closed on SHA-256 check when pinned
    bad_dir = tmp_path / "bad_weights"
    bad_dir.mkdir()
    for m in mod.SUBMISSION_MODELS:
        (bad_dir / m["filename"]).write_bytes(b"corrupted-checkpoint-bytes")
    if not str(mod.SUBMISSION_MODELS[0]["sha256"]).startswith("PENDING_"):
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            mod.ensure_submission_weights(bad_dir, download_missing=False, verify_sha256=True)
