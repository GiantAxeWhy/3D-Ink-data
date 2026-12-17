"""Comprehensive regression test suite for ALL 6 Round 9 P0 root-cause fixes & new modules."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

from ink3d.augment_ct3d import CT3DPhysicsAugConfig, apply_ct3d_physics_aug
from ink3d.dinovol.dense_head import PointDenseHead
from ink3d.losses import (
    LABEL_KIND_CURATED,
    LABEL_KIND_DUAL_READER,
    LABEL_KIND_SINGLE_TEACHER,
    Ink3DMultiTaskLoss,
    calibrate_continuous_confidence,
)
from ink3d.models.dinovol_unet3d import DinovolInkConfig, DinovolInkUNet3D
from ink3d.tifxyz_projector import (
    TifXYZSurface,
    load_dual_reader_consensus_2d,
    project_2d_ink_to_3d_crop,
)
from ink3d.train import L2SPAnchor, QuotaEpochSampler, ShardCubeDataset, canonical_scroll_family

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script_module(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_flat_sheet(z_val: float, grid_n: int = 13, scale: float = 0.25, offset_xy: float = 4.0) -> TifXYZSurface:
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


def test_p0_bug1_source_weight_scales_linearly_at_batch_size_1() -> None:
    """Fix for Bug #1: source_weight MUST scale loss and grad linearly at batch_size=1!"""
    torch.manual_seed(901)
    S = 24
    ink_t = torch.zeros(1, 1, S, S, S)
    ink_t[:, :, 12, 6:18, 6:18] = 1.0
    ink_m = torch.zeros(1, 1, S, S, S)
    ink_m[:, :, 12, 4:20, 4:20] = 1.0
    off_m = torch.zeros(1, 1, S, S, S)
    off_m[:, :, 7:9, 4:20, 4:20] = 1.0
    off_m[:, :, 16:18, 4:20, 4:20] = 1.0
    air_m = torch.zeros(1, 1, S, S, S)
    air_m[:, :, 0:2, :, :] = 1.0
    surf_t = ink_m.clone()
    surf_m = torch.ones_like(ink_m)

    uv_batch = {
        "uv_bce_zyx": torch.tensor([[[12.0, 10.0, 10.0], [12.0, 14.0, 14.0], [12.0, 5.0, 5.0], [12.0, 18.0, 18.0]]]),
        "uv_bce_normals_zyx": torch.tensor([[[1.0, 0.0, 0.0]] * 4]),
        "uv_bce_ink_target": torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
        "uv_bce_tile_id": torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
        "uv_bce_valid": torch.tensor([[True, True, True, True]]),
        "uv_rank_zyx": torch.tensor([[[12.0, 10.0, 10.0], [12.0, 14.0, 14.0], [12.0, 5.0, 5.0], [12.0, 18.0, 18.0]]]),
        "uv_rank_normals_zyx": torch.tensor([[[1.0, 0.0, 0.0]] * 4]),
        "uv_rank_ink_target": torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
        "uv_rank_tile_id": torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
        "uv_rank_valid": torch.tensor([[True, True, True, True]]),
    }

    base_logits = torch.randn(1, 1, S, S, S)
    base_surf = torch.randn(1, 1, S, S, S)
    loss_fn = Ink3DMultiTaskLoss(
        source_weight_ref=0.80,
        edge_grad_weight=0.10,
        uv_proj_bce_weight=0.40,
        uv_local_rank_weight=0.20,
        uv_depth_margin_weight=0.12,
        uv_proj_mode="prob_smoothmax",
        uv_bce_pos_weight=1.0,
        require_valid_m7_for_offsheet=True,
    )

    losses_by_w: dict[float, float] = {}
    gnorms_by_w: dict[float, float] = {}
    for w in (1.00, 0.80, 0.40):
        lg = base_logits.clone().detach().requires_grad_(True)
        sg = base_surf.clone().detach().requires_grad_(True)
        tot, _ = loss_fn(
            {"ink_logits": lg, "surface_logits": sg},
            ink_t, ink_m,
            surface_target=surf_t, surface_mask=surf_m,
            offsheet_neg_mask=off_m, air_neg_mask=air_m,
            is_curated=torch.tensor([True]),
            source_weight=torch.tensor([w]),
            uv_batch=uv_batch,
            has_valid_m7=torch.tensor([True]),
        )
        tot.backward()
        assert lg.grad is not None
        losses_by_w[w] = float(tot.item())
        gnorms_by_w[w] = float(lg.grad.norm().item())

    assert losses_by_w[0.40] / losses_by_w[1.00] == pytest.approx(0.40, abs=1e-5)
    assert gnorms_by_w[0.40] / gnorms_by_w[1.00] == pytest.approx(0.40, abs=1e-5)
    assert losses_by_w[0.80] / losses_by_w[1.00] == pytest.approx(0.80, abs=1e-5)


def test_p0_bug2_strict_scroll_family_cap_and_high_unique_coverage() -> None:
    """Fix for Bug #2: Replay real V8B/V9 1,453-cube pool and verify hard 18% family cap & >=85% coverage."""
    specs = [
        ("native_9.36um_curated", "PHerc0139", 200),
        ("native_9.36um_consensus", "PHerc0841", 120),
        ("native_8.64um_consensus", "PHerc0343P", 183),
        ("native_8.64um_consensus", "PHerc0343", 40),
        ("native_7.91um_teacher", "PHerc0172", 130),
        ("l2_curated", "PHercParis4", 200),
        ("l2_curated", "PHerc1667", 200),
        ("l2_curated", "PHerc0139", 180),
        ("l2_curated", "PHerc0841", 110),
        ("l2_curated", "PHerc0500P2", 90),
    ]
    domains: list[str] = []
    scrolls: list[str] = []
    for dom, sc, n in specs:
        domains.extend([dom] * n)
        scrolls.extend([sc] * n)

    dw = {
        "l2_curated": 0.42,
        "native_9.36um_curated": 0.13,
        "native_8.64um_consensus": 0.18,
        "native_9.36um_consensus": 0.15,
        "native_7.91um_teacher": 0.12,
    }
    sampler = QuotaEpochSampler(
        domains,
        scrolls,
        dw,
        num_samples=len(domains),
        max_scroll_share=0.18,
        strict_cap=True,
        max_repeats_per_item=2,
        group_scroll_families=True,
        seed=901,
    )
    draws = list(iter(sampler))
    st = sampler.last_epoch_stats
    assert len(draws) == 1453
    assert st["max_item_repeats"] <= 2
    assert st["unique_coverage"] >= 0.85
    # Verify NO canonical scroll family (including PHerc0343 + PHerc0343P combined!) exceeds 18.0%!
    assert canonical_scroll_family("PHerc0343") == canonical_scroll_family("PHerc0343P")
    for fam, share in st["family_shares"].items():
        assert share <= 0.1801, f"Family {fam} exceeded 18% hard cap: {share:.4f}"


def test_p0_bug3_fail_closed_no_m7_and_4p5_border_guard() -> None:
    """Fix for Bug #3: NO-M7 cubes strictly zero offsheet & uv_depth; ±4.5 out-of-bounds rejected."""
    S = 24
    logits = torch.randn(1, 1, S, S, S, requires_grad=True)
    ink_t = torch.zeros(1, 1, S, S, S)
    ink_t[:, :, 12, 6:18, 6:18] = 1.0
    ink_m = ink_t.clone()
    off_m = torch.zeros(1, 1, S, S, S)
    off_m[:, :, 7:9, 6:18, 6:18] = 1.0
    off_m[:, :, 16:18, 6:18, 6:18] = 1.0

    uv_inside = {
        "uv_rank_zyx": torch.tensor([[[12.0, 12.0, 12.0]]]),
        "uv_rank_normals_zyx": torch.tensor([[[1.0, 0.0, 0.0]]]),
        "uv_rank_ink_target": torch.tensor([[1.0]]),
        "uv_rank_tile_id": torch.tensor([[0]], dtype=torch.int32),
        "uv_rank_valid": torch.tensor([[True]]),
    }
    loss_fn = Ink3DMultiTaskLoss(
        ink_bce_weight=0.0,
        ink_dice_weight=0.0,
        offsheet_bleed_weight=0.55,
        uv_depth_margin_weight=0.12,
        require_valid_m7_for_offsheet=True,
    )

    # 1. has_valid_m7=False MUST strictly zero BOTH offsheet_bleed and uv_depth_margin!
    tot_no_m7, m_no = loss_fn(
        {"ink_logits": logits}, ink_t, ink_m,
        offsheet_neg_mask=off_m, is_curated=torch.tensor([True]),
        uv_batch=uv_inside, has_valid_m7=torch.tensor([False]),
    )
    assert float(tot_no_m7.item()) == 0.0
    assert m_no["offsheet_bleed"] == 0.0
    assert m_no["uv_depth_margin"] == 0.0

    # 2. Missing has_valid_m7=None under require_valid_m7_for_offsheet=True MUST also fail closed!
    tot_none, _ = loss_fn(
        {"ink_logits": logits}, ink_t, ink_m,
        offsheet_neg_mask=off_m, is_curated=torch.tensor([True]),
        uv_batch=uv_inside, has_valid_m7=None,
    )
    assert float(tot_none.item()) == 0.0

    # 3. Point near border (z=2.0 -> z-4.5=-2.5 out of bounds!) MUST NOT trigger depth margin on -4.5 side
    uv_border = {
        "uv_rank_zyx": torch.tensor([[[2.0, 12.0, 12.0]]]),
        "uv_rank_normals_zyx": torch.tensor([[[1.0, 0.0, 0.0]]]),
        "uv_rank_ink_target": torch.tensor([[1.0]]),
        "uv_rank_tile_id": torch.tensor([[0]], dtype=torch.int32),
        "uv_rank_valid": torch.tensor([[True]]),
    }
    off_only_neg_border = torch.zeros(1, 1, S, S, S)
    off_only_neg_border[:, :, 0:2, :, :] = 1.0  # border clamp target if bounds check were missing!
    tot_b, m_b = loss_fn(
        {"ink_logits": logits}, ink_t, ink_m,
        offsheet_neg_mask=off_only_neg_border, is_curated=torch.tensor([True]),
        uv_batch=uv_border, has_valid_m7=torch.tensor([True]),
    )
    assert m_b["uv_depth_margin"] == 0.0

    # 4. Valid interior point WITH valid M7 & safe guard produces strictly positive offsheet + depth margin!
    tot_ok, m_ok = loss_fn(
        {"ink_logits": logits}, ink_t, ink_m,
        offsheet_neg_mask=off_m, is_curated=torch.tensor([True]),
        uv_batch=uv_inside, has_valid_m7=torch.tensor([True]),
    )
    assert float(tot_ok.item()) > 0.0
    assert m_ok["offsheet_bleed"] > 0.0 and m_ok["uv_depth_margin"] > 0.0


def test_p0_bug4_split_uv_natural_prior_unbiased_smoothmax_and_label_kinds() -> None:
    """Fix for Bug #4: natural-prior UV BCE, unbiased prob smooth-max, and label_kind gating."""
    surf = _make_flat_sheet(14.0, grid_n=13, scale=0.25, offset_xy=2.0)  # spans [2..50]
    ink_2d = np.zeros((48, 48), dtype=np.uint8)
    ink_2d[16:26, 16:26] = 255  # sparse ~4.3% positive ink!
    dis_2d = np.full((48, 48), 25, dtype=np.uint8)
    proj = project_2d_ink_to_3d_crop(
        surf, ink_2d, (0, 0, 0), (28, 56, 56),
        disagreement_2d=dis_2d,
        uv_bce_samples=400,
        uv_rank_samples=400,
        uv_border_margin=5.0,
        sample_rng=np.random.default_rng(7),
    )
    assert proj.uv_samples is not None
    assert proj.reader_disagreement is not None
    bce_pos = float((proj.uv_samples["uv_bce_ink_target"] >= 0.5).mean())
    rank_pos = float((proj.uv_samples["uv_rank_ink_target"] >= 0.5).mean())
    assert bce_pos < 0.20, f"Natural UV BCE should stay near natural sparse rate, got {bce_pos:.3f}"
    assert rank_pos > bce_pos + 0.10, f"Stratified UV Rank should enrich positives vs natural BCE: {rank_pos:.3f} vs {bce_pos:.3f}"
    assert float(proj.uv_samples["uv_bce_zyx"].min()) >= 5.0

    # Verify prob_smoothmax has ZERO constant bias on uniform logit field!
    loss_fn = Ink3DMultiTaskLoss(
        uv_proj_mode="prob_smoothmax",
        uv_prob_tau=0.08,
        uv_bce_pos_weight=1.0,
        use_label_kind_overrides=True,
        use_continuous_confidence=True,
    )
    const_z = 0.73
    const_vol = torch.full((1, 1, 20, 20, 20), const_z)
    zyx = torch.tensor([[[10.0, 10.0, 10.0]]])
    nrm = torch.tensor([[[1.0, 0.0, 0.0]]])
    r_logit, _ = loss_fn._project_recto_logit(const_vol, zyx, nrm)
    assert float(r_logit.item()) == pytest.approx(const_z, abs=1e-4)

    # Verify per-label_kind overrides: single_teacher zeroes edge_grad & uv_local_rank; dual_reader zeroes edge_grad
    S = 20
    logits = torch.randn(1, 1, S, S, S)
    ink_t = torch.zeros(1, 1, S, S, S)
    ink_t[:, :, 10, 6:14, 6:14] = 1.0
    ink_m = torch.zeros(1, 1, S, S, S)
    ink_m[:, :, 10, 4:16, 4:16] = 1.0
    uv_b = {
        "uv_bce_zyx": torch.tensor([[[10.0, 8.0, 8.0], [10.0, 15.0, 15.0]]]),
        "uv_bce_normals_zyx": torch.tensor([[[1.0, 0.0, 0.0]] * 2]),
        "uv_bce_ink_target": torch.tensor([[1.0, 0.0]]),
        "uv_bce_tile_id": torch.tensor([[0, 0]], dtype=torch.int32),
        "uv_bce_valid": torch.tensor([[True, True]]),
        "uv_rank_zyx": torch.tensor([[[10.0, 8.0, 8.0], [10.0, 15.0, 15.0]]]),
        "uv_rank_normals_zyx": torch.tensor([[[1.0, 0.0, 0.0]] * 2]),
        "uv_rank_ink_target": torch.tensor([[1.0, 0.0]]),
        "uv_rank_tile_id": torch.tensor([[0, 0]], dtype=torch.int32),
        "uv_rank_valid": torch.tensor([[True, True]]),
    }
    _, m_cur = loss_fn({"ink_logits": logits}, ink_t, ink_m, label_kind=torch.tensor([LABEL_KIND_CURATED]), uv_batch=uv_b)
    _, m_dr = loss_fn({"ink_logits": logits}, ink_t, ink_m, label_kind=torch.tensor([LABEL_KIND_DUAL_READER]), uv_batch=uv_b)
    _, m_st = loss_fn({"ink_logits": logits}, ink_t, ink_m, label_kind=torch.tensor([LABEL_KIND_SINGLE_TEACHER]), uv_batch=uv_b)
    assert m_cur.get("edge_grad", 0.0) > 0.0 and m_cur.get("uv_local_rank", 0.0) > 0.0
    assert m_dr.get("edge_grad", 0.0) == 0.0 and m_dr.get("uv_local_rank", 0.0) > 0.0
    assert m_st.get("edge_grad", 0.0) == 0.0 and m_st.get("uv_local_rank", 0.0) == 0.0


def test_p0_bug5_dual_reader_fail_closed_and_continuous_confidence(tmp_path: Path) -> None:
    """Fix for Bug #5: fail-closed dual-reader shape check + continuous confidence curve."""
    p1 = tmp_path / "r1.tif"
    p2_bad = tmp_path / "r2_bad.tif"
    p2_ok = tmp_path / "r2_ok.tif"
    tifffile.imwrite(p1, np.full((16, 16), 140, dtype=np.uint8))
    tifffile.imwrite(p2_bad, np.full((16, 12), 140, dtype=np.uint8))
    tifffile.imwrite(p2_ok, np.full((16, 16), 120, dtype=np.uint8))

    with pytest.raises(ValueError, match="shape mismatch"):
        load_dual_reader_consensus_2d(p1, p2_bad, strict_shape=True)

    avg, agree, diff = load_dual_reader_consensus_2d(p1, p2_ok, return_disagreement=True, strict_shape=True)
    assert avg.shape == (16, 16) and agree is not None and diff is not None
    assert int(diff[0, 0]) == 20

    # Continuous confidence: agreed weak ink (m=0.50, d=0.04) stays well above 0.12; conflict decays sharply
    m_t = torch.tensor([0.50, 0.50, 0.70])
    d_t = torch.tensor([0.04, 0.40, 0.02])
    y, w = calibrate_continuous_confidence(m_t, d_t, low_floor=0.25, high_ceil=0.65)
    assert float(w[0].item()) > 0.30
    assert float(w[1].item()) < 0.05
    assert float(w[2].item()) > 0.95


def test_p0_bug6_decoupled_unfreeze_l2sp_physics_aug_wiseft_and_panel_gate(tmp_path: Path) -> None:
    """Fix for Bug #6: decoupled ViT/CNN unfreezing, L2-SP, 3D physics aug, WiSE-FT, SHA-256 panel cache & Go Gate."""
    # 1. Decoupled ViT vs CNN unfreezing
    class _StubDownProj(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.skip_channels = (8, 16, 32)
            self.stages = torch.nn.ModuleList([torch.nn.Conv3d(1, 8, 1), torch.nn.Conv3d(8, 16, 1), torch.nn.Conv3d(16, 32, 1)])

    class _StubBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_dim = 64
            self.patch_size = (8, 8, 8)
            self.down_projection = _StubDownProj()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(4)])
            self.norm = torch.nn.LayerNorm(64)
            self.return_embed_skips = True

        def forward_features(self, x: torch.Tensor, masks=None, view_kind: str = "global"):
            B, _, D, H, W = x.shape
            gd, gh, gw = D // 8, H // 8, W // 8
            toks = torch.randn(B, gd * gh * gw, 64, device=x.device, dtype=x.dtype)
            sks = [torch.randn(B, ch, D // (2 ** i), H // (2 ** i), W // (2 ** i)) for i, ch in enumerate((8, 16, 32))]
            return {"x_norm_patchtokens": toks, "embed_skips": sks}

    bb = _StubBackbone()
    dh = PointDenseHead(token_dim=64, skip_channels=(8, 16, 32), hidden_dim=32, out_dim=16, ink_dim=8, fpn_dim=16)
    cfg = DinovolInkConfig(dinovol_model_config={}, decoder_channels=(32, 24, 16, 8), crop_size=(32, 32, 32), grad_checkpoint=False, dense_head_config=dh.config_dict(), dense_head_z_chunk=8)
    model = DinovolInkUNet3D(cfg, backbone=bb, dense_head=dh)
    model.set_backbone_trainable(
        freeze_all=True,
        unfreeze_vit_blocks=1,
        unfreeze_cnn_stages=0,
        unfreeze_norm=False,
        freeze_dense_head=True,
    )
    assert all(p.requires_grad for p in model.backbone.blocks[-1].parameters())
    assert all(not p.requires_grad for blk in model.backbone.blocks[:-1] for p in blk.parameters())
    assert all(not p.requires_grad for p in model.backbone.down_projection.parameters())
    assert all(not p.requires_grad for p in model.backbone.norm.parameters())
    assert all(not p.requires_grad for p in model.dense_head.parameters())

    # 2. L2-SP Anchor: zero loss at theta_0, positive loss & non-zero grad after perturbation
    anchor_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    anchor = L2SPAnchor(model, anchor_sd, {"decoder": 0.3, "local_stem": 0.5, "vit": 2.0}, device=torch.device("cpu"))
    assert anchor.compute_loss_value() == pytest.approx(0.0, abs=1e-9)
    with torch.no_grad():
        for p in model.backbone.blocks[-1].parameters():
            if p.ndim >= 2:
                p.add_(0.1)
    assert anchor.compute_loss_value() > 0.0
    stats = anchor.apply_grad_and_measure()
    assert stats["l2sp_loss"] > 0.0 and stats["vit_grad_ratio"] > 0.0

    # 3. 3D Synchrotron Physics Domain Randomization
    rng = np.random.default_rng(42)
    ct_raw = rng.integers(30, 220, size=(32, 32, 32), dtype=np.uint8)
    ct_raw[:4, :, :] = 0  # exterior air/zero padding
    pcfg = CT3DPhysicsAugConfig(enabled=True, clean_prob=0.25, max_major_ops=2)
    n_clean = 0
    for _ in range(40):
        out_c, meta = apply_ct3d_physics_aug(ct_raw, "robust", pcfg, rng)
        assert out_c.shape == ct_raw.shape and out_c.dtype == np.float32 and np.isfinite(out_c).all()
        if meta["clean"]:
            n_clean += 1
        major_cnt = sum(1 for op in meta["ops"] if op in ("aniso_psf", "lowfreq_field", "gamma"))
        assert major_cnt <= 2
    assert 3 <= n_clean <= 25

    # 4. WiSE-FT EMA interpolation exact math
    wise_mod = _load_script_module("wise_ft")
    ca, cb = tmp_path / "a.pt", tmp_path / "b.pt"
    out_w = tmp_path / "wise.pt"
    torch.save({"ema_model": {"w": torch.full((4, 4), 2.0), "step": torch.tensor(10)}, "model": {"w": torch.full((4, 4), 2.0), "step": torch.tensor(10)}}, ca)
    torch.save({"ema_model": {"w": torch.full((4, 4), 6.0), "step": torch.tensor(20)}, "model": {"w": torch.full((4, 4), 6.0), "step": torch.tensor(20)}}, cb)
    prov = wise_mod.interpolate_ema_checkpoints(ca, cb, 0.25, out_w)
    merged = torch.load(out_w, map_location="cpu", weights_only=False)
    assert torch.allclose(merged["ema_model"]["w"], torch.full((4, 4), 3.0))
    assert int(merged["ema_model"]["step"].item()) == 10
    assert len(prov["parent_a_sha256"]) == 64

    # 5. eval_round9_panel SHA-256 cache validation & Hard Go/No-Go Gate
    ev_mod = _load_script_module("eval_round9_panel")
    expected_ckpts = {
        "slotA": {"sha256": "aaa"}, "slotB": {"sha256": "bbb"}, "slotC": {"sha256": "ccc"}
    }
    good_cache = {
        "eval_settings": {"crop_size": 192, "overlap": 0.50, "tta_mode": 4, "tile_mode": "centered"},
        "checkpoints": expected_ckpts,
    }
    assert ev_mod.is_valid_cached_target(good_cache, expected_ckpts, crop_size=192, overlap=0.50, tta_mode=4, tile_mode="centered") is True
    changed_ckpts = {"slotA": {"sha256": "aaa"}, "slotB": {"sha256": "DIFFERENT"}, "slotC": {"sha256": "ccc"}}
    assert ev_mod.is_valid_cached_target(good_cache, changed_ckpts, crop_size=192, overlap=0.50, tta_mode=4, tile_mode="centered") is False

    pass_row = {
        "macro_auc": 0.795, "macro_ap": 0.680, "macro_local64_auc": 0.785,
        "native_local64_auc": 0.770, "native_macro_auc": 0.760, "mean_CP": 1.80, "mean_D_gain": 0.070,
        "per_target_auc": {"nat864_0009B": 0.855, "nat936_0814": 0.725, "blind864_0306B": 0.695, "curL2_0009B": 0.865, "curL2_0814": 0.840, "curNat936_w044": 0.795},
        "per_target_local64": {"nat864_0009B": 0.820, "nat936_0814": 0.710, "blind864_0306B": 0.765, "curL2_0009B": 0.820, "curL2_0814": 0.850, "curNat936_w044": 0.745},
    }
    assert ev_mod.evaluate_round9_go_gate(pass_row)["passed"] is True
    fail_row = dict(pass_row)
    fail_row["per_target_auc"] = dict(pass_row["per_target_auc"], blind864_0306B=0.640)
    res_fail = ev_mod.evaluate_round9_go_gate(fail_row)
    assert res_fail["passed"] is False and any("blind864_0306B.auc" in s for s in res_fail["failed_checks"])


def test_p0_decoder_aux_loss_breaks_branch_unidentifiability() -> None:
    """Verify decoder_aux_weight & decoder_blank_weight backpropagate cleanly into decoder_logits."""
    S = 16
    dec = torch.randn(1, 1, S, S, S, requires_grad=True)
    sh = torch.randn(1, 1, S, S, S, requires_grad=True)
    ink_t = torch.zeros(1, 1, S, S, S)
    ink_t[:, :, 8, 4:10, 4:10] = 1.0
    ink_m = torch.zeros(1, 1, S, S, S)
    ink_m[:, :, 8, 2:14, 2:14] = 1.0
    loss_fn = Ink3DMultiTaskLoss(
        ink_bce_weight=0.0, ink_dice_weight=0.0,
        decoder_aux_weight=0.15, decoder_blank_weight=0.05,
    )
    tot, m = loss_fn(
        {"ink_logits": dec + sh, "decoder_logits": dec},
        ink_t, ink_m, is_curated=torch.tensor([True]),
    )
    tot.backward()
    assert m["decoder_aux"] > 0.0 and m["decoder_blank"] > 0.0
    assert dec.grad is not None and float(dec.grad.abs().sum().item()) > 0.0
    assert sh.grad is None or float(sh.grad.abs().sum().item()) == 0.0


def test_stage3_atlas_catalog_compliance_renderer_and_dual_reader_fusion() -> None:
    """Verify Stage 3 ATLAS-15k (fabd0c5) GP rejection, surface rendering & recto-face fusion."""
    cat_mod = _load_script_module("build_atlas_catalog")
    sh_mod = _load_script_module("build_atlas_shards")

    # 1. Fail-closed GP exclusion, 3DINK_PRIZE_ALLOWED check & PHerc0483 blind holdout
    fake_rows = [
        {"id": "gp1", "scroll": "PHerc0125", "scan": "", "voxel_um": 9.362, "size_vx": [400, 400], "centre_xyz": [500, 500, 500], "box_min_xyz": [300, 300, 300], "box_max_xyz": [700, 700, 700], "area_cm2": 0.5, "3DINK_PRIZE_ALLOWED": True},
        {"id": "disallowed", "scroll": "PHerc0175A", "scan": "", "voxel_um": 8.64, "size_vx": [400, 400], "centre_xyz": [500, 500, 500], "box_min_xyz": [300, 300, 300], "box_max_xyz": [700, 700, 700], "area_cm2": 0.5, "3DINK_PRIZE_ALLOWED": False},
        {"id": "val_dup", "scroll": "PHerc0306B", "scan": "", "voxel_um": 8.64, "size_vx": [400, 400], "centre_xyz": [500, 500, 500], "box_min_xyz": [300, 300, 300], "box_max_xyz": [700, 700, 700], "area_cm2": 0.5, "3DINK_PRIZE_ALLOWED": True},
        {"id": "ok_0175", "scroll": "PHerc0175A", "scan": "", "voxel_um": 8.64, "size_vx": [400, 400], "centre_xyz": [500, 500, 500], "box_min_xyz": [300, 300, 300], "box_max_xyz": [700, 700, 700], "area_cm2": 0.5, "3DINK_PRIZE_ALLOWED": True},
        {"id": "ok_0483", "scroll": "PHerc0483A", "scan": "", "voxel_um": 8.64, "size_vx": [400, 400], "centre_xyz": [500, 500, 500], "box_min_xyz": [300, 300, 300], "box_max_xyz": [700, 700, 700], "area_cm2": 0.5, "3DINK_PRIZE_ALLOWED": True},
        {"id": "ok_0846", "scroll": "PHerc0846A", "scan": "", "voxel_um": 9.362, "size_vx": [400, 400], "centre_xyz": [500, 500, 500], "box_min_xyz": [300, 300, 300], "box_max_xyz": [700, 700, 700], "area_cm2": 0.5, "3DINK_PRIZE_ALLOWED": True},
    ]
    cat = cat_mod.filter_and_select_atlas_patches(fake_rows, include_0483_in_train=False)
    assert cat["rejected_counts"]["gp_scroll"] == 1
    assert cat["rejected_counts"]["not_allowed_flag"] == 1
    assert cat["rejected_counts"]["existing_train_val"] == 1
    assert cat["total_selected_patches"] == 3
    by_id = {p["patch_id"]: p for p in cat["patches"]}
    assert by_id["ok_0175"]["split"] == "train" and by_id["ok_0175"]["surface_m7_url"] is not None
    assert by_id["ok_0846"]["split"] == "train" and by_id["ok_0846"]["domain"] == "atlas_9.36um"
    assert by_id["ok_0483"]["split"] == "val" and by_id["ok_0483"]["domain"] == "val_atlas_8.64um_blind"

    # 2. ATLAS 2-voxel grid -> TifXYZSurface & 33-slice surface-volume renderer
    gy, gx = np.meshgrid(np.arange(9, dtype=np.float32), np.arange(9, dtype=np.float32), indexing="ij")
    row = {"id": "synth", "x": 8.0 + 2.0 * gx, "y": 8.0 + 2.0 * gy, "z": np.full_like(gx, 20.0)}
    surf, cov = sh_mod.atlas_row_to_surface(row)
    assert cov == 1.0 and surf.scale_y == 0.5 and surf.scale_x == 0.5
    ct_vol = np.zeros((42, 40, 40), dtype=np.uint8)
    ct_vol[20, :, :] = 200  # bright recto sheet at z=20
    sv, ok_uv, _ = sh_mod.render_surface_volume_33(ct_vol, surf, half_depth=16, upsample=2)
    assert sv.shape == (33, 16, 16)
    assert bool(ok_uv.all())
    assert int(sv[16, 8, 8]) >= 195 and int(sv[0, 8, 8]) == 0

    # 3. Dual-reader recto-face selection & scale-matched [0.25..0.75] baseline calibration
    valid_uv = np.ones((32, 32), dtype=bool)
    stroke = np.zeros((32, 32), dtype=np.float32)
    stroke[8:24, 12:20] = 1.0
    # True letters on REVERSE face; forward face is baseline ~0.26 noise for both readers
    r4_fwd = np.full((32, 32), 66, dtype=np.uint8)
    ink9_fwd = np.full((32, 32), 68, dtype=np.uint8)
    r4_rev = np.rint((0.26 + 0.52 * stroke) * 255.0).astype(np.uint8)
    ink9_rev = np.rint((0.26 + 0.48 * stroke) * 255.0).astype(np.uint8)
    avg_u8, agree, diff_u8, st = sh_mod.fuse_dual_reader_faces(r4_fwd, r4_rev, ink9_fwd, ink9_rev, valid_uv)
    assert st["chosen_face"] == "reverse"
    assert st["corr_rev"] > 0.95
    assert st["mean_disagreement"] < 0.05
    # Output stays on raw [0.25..0.75] scale matching PHerc0841 for Ink3DMultiTaskLoss._calibrate_targets(0.25, 0.65)
    assert 180.0 < float(avg_u8[16, 16]) < 210.0 and 60.0 < float(avg_u8[2, 2]) < 75.0
    assert bool(agree[16, 16]) and bool(agree[2, 2])

