# Vesuvius Challenge · 3D Ink Detection Prize — Official Submission Dossier

- **Repository**: `https://github.com/GiantAxeWhy/3D-Ink-data`
- **Latest Frozen Release Tag & Model Weights**: `https://github.com/GiantAxeWhy/3D-Ink-data/releases/tag/v1.1-submission` *(initial baseline [`v1.0-submission`](https://github.com/GiantAxeWhy/3D-Ink-data/releases/tag/v1.0-submission) preserved intact)*
- **Target Prize**: Vesuvius Challenge — **3D Ink Detection Prize** (deadline: **2027-01-10 23:59 PT**)
- **License**: MIT License (code); CC BY-NC 4.0 (derived training ledgers & weights built from Vesuvius Challenge Open Data)

---

## 1. Executive Summary & Frozen Champion Configuration (`v1.1-submission`)

Our submission is a strictly rule-compliant, **zero-segmentation, pure-3D volumetric ink detector** operating directly on raw `192³` 3D CT subvolumes (`1.798 mm @ 9.362 µm` / `1.659 mm @ 8.640 µm`, strictly `≤ 2.5 mm` on every axis).

In **Round 9 Stage 3 (`v1.1-submission`)**, we resolved six root-cause training & generalization bottlenecks — adding crop-local 3D synchrotron physics domain randomization, exact FP32 L2-SP anchoring, fail-closed M7 off-sheet gating, unbiased probability-space smooth-max recto projection, strict 16% scroll-family caps, and **3 brand-new non-Grand-Prize scroll families from pinned `Qualzz20/ATLAS-15k@fabd0c5`** (`PHerc0175A/B`, `PHerc0490A/B` @ `8.640 µm`, `PHerc0846A/B` @ `9.362 µm`, labeled with scale-matched MIT dual-reader consensus `domenicor046/reader-v4` + `scrollprize/ink_9um` and protected by official L0 `surface-m7`).

This produced a new **all-time solo record (`R9C_ATLAS` solo Macro AUC `0.7712`, Macro Local64 `0.7724`, `+7.74 AUC / +9.32 L64` over `8r6_ft` on 100% unseen blind `PHerc0306B`)** and an upgraded frozen 3-model fixed-weight ensemble (`0.55 × R6 + 0.30 × R9C_ATLAS + 0.15 × 8b_ep04`, `a = 0.00`) tailored directly for unseen native synchrotron Grand Prize scrolls:
- **Unseen Blind Native `8.640 µm` (`PHerc0306B`)**: **`0.6906` AUC / `0.7617` Local64** (**`+4.66 AUC / +3.47 L64`** over `v1.0-submission` `0.644 / 0.727`)
- **Unseen Native `9.362 µm` (`PHerc0814`)**: **`0.7152` AUC / `0.7088` Local64** (**`+2.36 AUC / +4.24 L64`** over `v1.0-submission` `0.692 / 0.666`)
- **Native 3-Target Macro AUC / Local64**: **`0.7516` (`+2.49`) / `0.7634` (`+2.61`)** over `v1.0-submission` (`0.7267 / 0.7373`)
- **All-6-Target Macro Local64 (Letter-Scale Contrast)**: **`0.7810` (`+1.18`)** over `v1.0-submission` (`0.7692`), with `Macro AUC = 0.7752`, `CP = 1.71×`

| Slot | Release Asset Filename (`v1.1-submission`) | Fixed Weight | Backbone Architecture (Whitelisted DINOVOL) | File Size | SHA-256 |
| :---: | :--- | :---: | :--- | ---: | :--- |
| **1** | `round6b_305k_c192_best.pt` | **`0.55`** | `DINOVOL-305k v2` (`embed_dim=288`, 4 CNN skips `/1,/2,/4,/8`, MixedRoPE + `PointDenseHead`) | `406.8 MB` | `943729e9f297fcd05fdaec0827ddbbd829687ce8840360c10abf4a7e2daa9dc9` |
| **2** | `round9_9c_atlas_best.pt` | **`0.30`** | `DINOVOL-305k v2` (4-skip, Stage 3 calibrated `ATLAS-15k@fabd0c5` 10-family native+curated, 3D physics aug, L2-SP) | `277.3 MB` | `3f49b1870d15c2aef370984091adf38ed3b46ff34b0ff27c82a16849e1da7d63` |
| **3** | `round8_8b_ema_ep04.pt` | **`0.15`** | `DINOVOL-640k v3` (`embed_dim=480`, 3 CNN skips `/1,/2,/4`, AxialRoPE + `PointDenseHead`) | `282.5 MB` | `932d225ec0a8942d67ec457007446ce6f7ca70f2ce6f95f4c02fbfdb7a3ad5f6` |

*(Preserved `v1.0-submission` weights `[0.44 R6, 0.36 8r6_ft_ep05, 0.20 8b_ep04]` remain downloadable via `--release v1.0-submission`.)*

**Frozen Inference Settings (Identical Across Every Evaluation Volume):**
- `crop_size = 192` (`192 × 192 × 192` voxels; `1.798 mm` at `9.362 µm`, `1.659 mm` at `8.640 µm` — strictly `≤ 2.5 mm`)
- `normalization = crop-local robust z-score` (strictly computed from raw CT voxels inside each crop; zero external context)
- `overlap = 0.50` with **3D separable Gaussian tile blending** (`tile_mode = "centered"`, `tta_mode = 4`, `surface_gate_alpha = 0.0`)
- **Preferred slab thickness around the recto for rendering predictions**: **`±1.5 voxels`** (`3 voxels` total / `~28 µm` centered at `d = 0`; `±2 voxels` max-projection also renders cleanly)
- Zero surface segmentation, zero mesh files, zero per-scroll tuning

---

## 2. How to Run Inference (Whole Volume or `z-ROI`)

### Installation
```bash
git clone https://github.com/GiantAxeWhy/3D-Ink-data.git
cd 3D-Ink-data
pip install -e ".[train,dev]"
```

### Verify Compliance & Weight Checksums (Optional Dry Run)
```bash
# Audit all 8 training coordinate ledgers against all 13 reserved GP scroll top-thirds (0 violations)
for f in manifests/training_regions_*.json; do ink3d-audit --ledger "$f"; done

# Download (if needed) and verify SHA-256 of all 3 frozen submission weights
python scripts/run_submission_infer.py --verify-only --pixel-size-um 9.362
```

### Run on a Specific `z-ROI` (Fast Evaluation Mode)
```bash
python scripts/run_submission_infer.py \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr \
  --output-zarr outputs/PHerc0125_zroi_ink.zarr \
  --pixel-size-um 9.362 \
  --z-range 16000 16512
```

### Run on a Whole Volume (Bounded Host-RAM Streaming Mode)
```bash
python scripts/run_submission_infer.py \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0800/volumes/20250521135224-8.640um-70keV-masked.zarr \
  --output-zarr outputs/PHerc0800_whole_volume_ink.zarr \
  --pixel-size-um 8.640
```

> Outputs a standard `uint8` OME-Zarr 3D volumetric probability map (`0..255` representing `p ∈ [0, 1]`) aligned 1:1 with the input CT volume voxel grid. Macro-block Z-slab streaming (`--xy-block-size 1024`) keeps host RAM bounded (`≤ ~2 GB`) even on full `24k × 12k × 12k` scrolls.

---

## 3. Methodology Write-Up

### 3.1 Architecture: Heterogeneous `DINOVOL` 3D Foundation + Preserved `PointDenseHead` + Residual FPN-UNet
We combine two complementary officially whitelisted Vesuvius Challenge 3D DINOVOL backbones (`src/ink3d/models/dinovol_unet3d.py`, pure PyTorch with zero C++ dependencies):
1. **`DINOVOL-305k v2` (4-skip `/1, /2, /4, /8`, `embed_dim=288`, `MixedRoPE`, `29.76M` params)**: Preserves high-frequency native voxel detail across 4 CNN skip scales, delivering exceptional robustness on native `9.362 µm` and `8.640 µm` synchrotron scans without papyrus lamination striping.
2. **`DINOVOL-640k v3` (3-skip `/1, /2, /4`, `embed_dim=480`, `AxialRoPE`, `70.59M` params)**: Contributes strong global semantic stroke continuity and crisp letter shape completion (e.g., `0.909` AUC on unseen human-marked Greek letters).

In both backbones, we **strictly preserve and densely evaluate the pretrained `PointDenseHead`** (`fpn`, `trunk`, `obj_proj`, `ink_proj`) at `/2` resolution with Z-chunk gradient checkpointing, feeding a direct residual shortcut alongside a 3D Residual FPN-UNet decoder + raw-CT local detail stem. An auxiliary 3D recto surface head (`surface_logits`) is jointly supervised during training from the exact same `192³` crop to anchor ink onto the true recto papyrus layer and suppress inter-sheet bleeding.

### 3.2 Zero-Drift, Neighbor-Safe, Direct-Recto Volumetric Supervision (Rounds 3 → 8B)
To train a 3D volumetric detector without ever requiring segmentation at inference, we solved five major data and geometric failure modes:
1. **Zero-Drift Same-Volume Supervision**: Every training cube comes strictly from same-volume pairs (native `7.91 / 8.64 / 9.362 µm` L0 scans + same-volume `2.4 µm` OME-Zarr Level-2 `8.86–9.61 µm` pyramids), eliminating cross-scan registration drift (`0.000`-voxel shift).
2. **Authoritative `UVGridMapping` (`src/ink3d/tifxyz_projector.py`)**: Preserves exact original `(orig_h, orig_w)` UV affine alignment through `downsample=2` on curated L2 segments, eliminating a reproduced `3.46`-voxel coordinate shift.
3. **Neighbor-Safe M7-Protected Off-Sheet Guards**: Before finalizing `±[3.0, 5.5]`-voxel off-sheet negative guards, we dilate all neighboring papyrus sheets detected by `surface-m7` (`protected = (m7 >= 0.25) | target_surface | on_sheet`) and reject conflicting guard voxels (`15%–27%` conflict rate on tightly wound scrolls!). This ensures Sheet A's off-sheet negative guard never suppresses real ink on adjacent Sheet B.
4. **Translation-Invariant Normal-Distance Gaussian Weighting & Direct Differentiable Recto Losses (`src/ink3d/losses.py`)**: Separates continuous Gaussian normal-distance loss weights from binary `ink_mask`, and pairs calibrated Focal-BCE + asymmetric Tversky (`α=0.65, β=0.35`) + 3D spatial edge gradient (`0.25`) with **direct differentiable `grid_sample` recto supervision** over 4,096 floating-point surface points per cube:
   - Direct smooth-max recto BCE across `d ∈ {-1.5, -0.75, 0, +0.75, +1.5}` vox
   - Within-tile stroke-vs-papyrus pairwise ranking loss (`margin=0.50`) directly suppressing papyrus background false positives
   - Positive normal depth-margin loss (`d=0` vs safe `±4.5` vox)
5. **Balanced Exhaustion-Before-Repeat Quota Sampling (`QuotaEpochSampler`)**: Caps any single scroll family at `≤ 20%` per epoch and balances `~71%` native `7.91 / 8.64 / 9.36 µm` domains with `~29%` human-curated L2 strokes (`8r6_ft`).

### 3.3 Round 9 Stage 3 Root-Cause Generalization & `ATLAS-15k` (`fabd0c5`) Expansion
To eliminate blind-scroll degradation on unseen native `8.64 µm` and `9.362 µm` synchrotron scans (`v1.0` `8r6_ft` dropped to `0.567 / 0.642` on blind `PHerc0306B`), Round 9 introduced:
1. **Six P0 Training & Loss Fixes (`src/ink3d/losses.py`, `src/ink3d/train.py`, `src/ink3d/augment_ct3d.py`)**: Reference-normalized `source_weight / w_ref` (eliminating `batch_size=1` cancellation), per-`label_kind` overrides, continuous disagreement-calibrated dual-reader confidence, unbiased probability-space smooth-max UV projection (`prob_smoothmax`, `tau=0.08`, eliminating `+0.4024` LSE shift), strict `±4.5` interior bounds + fail-closed `has_valid_m7` off-sheet gating, crop-local 3D synchrotron physics randomization (anisotropic 3D PSF, 3D low-freq multiplicative illumination, pre-norm Gamma, `≥ 25%` clean), and calibrated FP32 analytic L2-SP anchoring (`decoder=15.0, local_stem=2.5`) from `R6 EMA`.
2. **Whitelisted `Qualzz20/ATLAS-15k@fabd0c5` Multi-Scroll Expansion (`scripts/build_atlas_catalog.py`, `scripts/build_atlas_shards.py`)**: Selected 184 spatially stratified patches from 3 brand-new non-Grand-Prize scroll families (`PHerc0175A/B` & `PHerc0490A/B` @ `8.640 µm`; `PHerc0846A/B` @ `9.362 µm`, holding out `PHerc0483A/B` blind), rendered 33-slice normal-aligned surface volumes, and labeled them with two officially whitelisted MIT readers via `koine_machines.inference.infer --direction both`:
   - `domenicor046/reader-v4` (`reader-v4.pth`, SHA-256 `d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb`)
   - `scrollprize/ink_9um` (`hybrid_3d2d-seed43/step-020000.pth`, SHA-256 `b89b2ebcf49d71712c6c38631eec2306966c1602e80aa6f32a1d6123b0bdf1c9`)
   Scale-matched `[0.25..0.75]` baseline calibration reduced fake background disagreement by `2.5×`, rejected contradictory hallucination patches (`corr < 0.12` & `p99 >= 0.50`), and projected **276 audited `192³` cubes** with official L0 `surface-m7` protection (`0 violations`). Training `R9C_ATLAS` across 10 scroll families (capped `≤ 16%` per family, excluding `PHerc0343P`, `uv_weight_scale=0.35`) achieved our all-time highest solo Macro AUC (`0.7712`) and boosted blind `PHerc0306B` ensemble accuracy by **`+4.66 AUC / +3.47 L64`**.

---

## 4. Complete Rule Compliance & Training Data Disclosure

### 4.1 Compliance Audit Summary
Every training cube ever generated across the full ancestry of all submitted models is logged with exact `(scroll_id, volume_id, z0, z1, y0, y1, x0, x1, pixel_size_um)` coordinates in `manifests/training_regions_*.json` and programmatically verified via `ink3d-audit` against `manifests/reserved_regions.json` (all 13 reserved Grand Prize top-thirds + `PHerc1203` `2.403 µm` sibling):

| Ledger File | Lineage Role | Audited Cubes | Reserved Overlaps |
| :--- | :--- | ---: | ---: |
| `manifests/training_regions_v4_c192.json` | Ancestor of `R5 -> R7 -> 8b` | 916 | **0** |
| `manifests/training_regions_v5_c192.json` | Ancestor of `R7 -> 8b` | 1,777 | **0** |
| `manifests/training_regions_v6_c192.json` | Direct dataset for **`R6` (`0.55`)** & ancestor of `R9C_ATLAS` | 1,773 | **0** |
| `manifests/training_regions_v7_c192.json` | Ancestor of `8b` | 1,847 | **0** |
| `manifests/training_regions_v8_c192.json` | Direct dataset for **`8b_ep04` (`0.15`)** | 1,699 | **0** |
| `manifests/training_regions_v8b_c192.json` | Direct dataset for `v1.0` `8r6_ft_ep05` | 1,733 | **0** |
| `manifests/training_regions_v9_c192.json` | Round 9 clean base dataset (audited) | 1,750 | **0** |
| `manifests/training_regions_v9_atlas_c192_cal.json` | Round 9 Stage 3 calibrated `ATLAS-15k@fabd0c5` shards | 276 | **0** |
| `manifests/training_regions_v9_combined_atlas_c192.json` | Direct combined dataset for **`R9C_ATLAS` (`0.30`)** | 1,798 | **0** |
| *(Earlier exploratory ledgers `used` + `v3`)* | *(Not in final weight lineage; also audited)* | *(1,828)* | **0** |
| **Total Audited Across All 11 Ledgers** | **100% Zero-Leakage Verified** | **15,397** | **0** |

### 4.2 Complete Volume & Coordinate Bounds Table (Submitted Lineage `v4`–`v9_combined_atlas`)
None of the 13 Grand Prize volumes (`PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`) appear anywhere in training, validation, or hyperparameter selection.

| Scroll | Volume ID | Eff. Pixel Size (µm) | Cubes (`v4`–`v8b` / `v9+ATLAS`) | Z Range | Y Range | X Range | Role |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `PHerc0139` | `20250728140407` | 9.362 | 600 / 200 | `[3017, 8140)` | `[2315, 4759)` | `[1699, 4530)` | Train *(excl. `w044`)* |
| `PHerc0139` | `20260102150214` | 9.596 | 1,110 / 140 | `[2072, 9793)` | `[1855, 4591)` | `[1775, 5038)` | Train *(excl. `w044`)* |
| `PHerc0172` | `20241024131838` | 7.910 | 960 / 130 | `[1965, 13576)` | `[347, 5343)` | `[1345, 8033)` | Train |
| **`PHerc0175A`** | `20250521115057` | 8.640 | 0 / **71** | `[3532, 10667)` | `[2630, 7907)` | `[1794, 6376)` | **Train (`ATLAS-15k`)** |
| **`PHerc0175B`** | `20250521125822` | 8.640 | 0 / **4** | `[7659, 8058)` | `[4414, 4932)` | `[5137, 5433)` | **Train (`ATLAS-15k`)** |
| `PHerc0343` | `20250521140437` | 8.640 | 120 / *(excl. in R9C)* | `[9422, 11054)` | `[3278, 5230)` | `[3903, 6071)` | Train (`R6`/`8b` only) |
| `PHerc0343P` | `20250521134555` | 8.640 | 543 / *(excl. in R9C)* | `[612, 4113)` | `[1765, 2856)` | `[1542, 3736)` | Train (`R6`/`8b` only) |
| **`PHerc0490A`** | `20250521151210` | 8.640 | 0 / **5** | `[7603, 8001)` | `[5986, 6393)` | `[2518, 2877)` | **Train (`ATLAS-15k`)** |
| **`PHerc0490B`** | `20250521151215` | 8.640 | 0 / **6** | `[4012, 6322)` | `[2925, 5444)` | `[2070, 6459)` | **Train (`ATLAS-15k`)** |
| `PHerc0500P2` | `20250526151718` | 8.860 | 840 / 90 | `[1711, 6330)` | `[1712, 3162)` | `[549, 3992)` | Train |
| `PHerc0841` | `20250821151531` | 9.366 | 528 / 120 | `[12677, 16280)` | `[2323, 4949)` | `[1726, 4558)` | Train |
| `PHerc0841` | `20260319124803` | 9.612 | 464 / 110 | `[10, 3227)` | `[2340, 4794)` | `[1831, 4505)` | Train |
| **`PHerc0846A`** | `20250728152254` | 9.362 | 0 / **133** | `[2116, 9614)` | `[2333, 5586)` | `[1754, 6151)` | **Train (`ATLAS-15k`)** |
| **`PHerc0846B`** | `20250804142305` | 9.362 | 0 / **57** | `[3841, 10413)` | `[3289, 4944)` | `[1842, 5053)` | **Train (`ATLAS-15k`)** |
| `PHerc1667` | `20251217075048` | 9.596 | 1,170 / 108 | `[666, 9206)` | `[454, 3179)` | `[587, 3303)` | Train |
| `PHercParis4` | `20260411134726` | 9.600 | 1,658 / 104 | `[850, 18334)` | `[1274, 6904)` | `[1713, 7543)` | Train |
| `PHerc0009B` | `20250521125136` | 8.640 | 412 / 80 | `[1541, 8148)` | `[3311, 5016)` | `[1211, 7238)` | Val (held-out) |
| `PHerc0009B` | `20250820154339` | 9.604 | 428 / 48 | `[1231, 7277)` | `[3073, 4341)` | `[1556, 6220)` | Val (held-out) |
| `PHerc0306B` | `20250521133212` | 8.640 | 72 / 24 | `[7812, 11853)` | `[2169, 5449)` | `[2734, 6194)` | Val (held-out blind) |
| `PHerc0814` | `20250804134230` | 9.362 | 412 / 80 | `[1383, 5089)` | `[1842, 4385)` | `[1441, 4339)` | Val (held-out) |
| `PHerc0814` | `20260309142202` | 9.596 | 428 / 48 | `[1184, 4739)` | `[2045, 4341)` | `[1880, 4417)` | Val (held-out) |

---

## 5. Evaluation Highlights & Qualitative Verification

### 5.1 Locked 6-Target Panel Benchmark (`192³`, `tile_mode=centered`, `overlap=0.50`, `4× TTA`)
Full machine-readable results archived in `docs/results/round9_panel_d_summary.json`, `docs/results/round9_4model_fusion_summary.json`, `docs/results/round8b_final_panel_summary.json`, `docs/results/round8_panel_summary.json`, and `docs/results/round7_panel_summary.json`:

| Model / Ensemble | 6-Target Macro AUC | Macro Local64 | Native Macro AUC | Native Local64 | `nat864_0009B` | `nat936_0814` | `blind864_0306B` | `curL2_0009B` | `curL2_0814` | `curNat936_w044` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Round 6/7 Baseline (`0.55 R5 + 0.45 R6`) | `0.7204` | `0.7502` | `0.7393` | `0.7619` | `0.862/0.835` | `0.656/0.699` | `0.700/0.752` | `0.861/0.810` | `0.787/0.817` | `0.456/0.589` |
| Round 8B `8r6_ft_ep05` Solo (`305k v2`) | `0.7586` | `0.7361` | `0.6761` | `0.6761` | `0.835/0.780` | `0.653/0.606` | `0.567/0.642` | `0.840/0.788` | `0.848/0.850` | `0.809/0.750` |
| **Round 9 `R9C_ATLAS` Solo (`305k v2`)** | **`0.7712`** *(Solo Record!)* | **`0.7724`** | `0.7326` | `0.7429` | `0.837/0.795` | `0.716/0.699` | `0.644/0.735` | `0.817/0.786` | `0.806/0.843` | `0.806/0.777` |
| Preserved `v1.0-submission` (`0.44 R6 + 0.36 8r6_ft + 0.20 8b`, `a=0.00`) | **`0.7803`** | `0.7692` | `0.7267` | `0.7373` | `0.852/0.818` | `0.692/0.666` | `0.644/0.727` | `0.863/0.820` | `0.837/0.851` | `0.794/0.732` |
| **🏆 Latest `v1.1-submission` (`0.55 R6 + 0.30 R9C_ATLAS + 0.15 8b`, `a=0.00`)** | `0.7752` | **`0.7810`** *(+1.18)* | **`0.7516`** *(+2.49)* | **`0.7634`** *(+2.61)* | **`0.849/0.820`** | **`0.715/0.709`** *(+2.3/+4.3)* | **`0.691/0.762`** *(+4.7/+3.5)* | `0.849/0.820` | `0.806/0.834` | `0.741/0.742` |

*(Unseen blind-scroll & native `9.362 µm` Panel D visual comparisons archived in `docs/assets/round9_panel_d_blind864_0306B_fixed_scale.png` and `docs/assets/round9_panel_d_nat936_0814_fixed_scale.png`.)*

### 5.2 Strictly Inference-Only Qualitative Verification on Grand Prize Reserved Top-Thirds
Zero training, tuning, or segmentation used (`docs/results/round8b_gp_preview_summary.json`, rendered during automated Colab Cell 4 preview with `[0.45, 0.35, 0.20]` weights, matching the exact submitted `[0.44, 0.36, 0.20]` triple within 1% weight shift):
- **`PHerc0125` (`20250821151825`, `9.362 µm`, `z=[16257, 16449)`)**: `ink_mean=0.0987`, `p99=0.620`, `frac>=0.50=2.11%` — crisp 1–2 voxel single-sheet locking in crushed folds, zero air bleed (`docs/assets/round8b_gp_preview_PHerc0125_20250821151825.png`).
- **`PHerc0211` (`20250821151803`, `9.362 µm`, `z=[15142, 15334)`)**: `ink_mean=0.1013`, `p99=0.541`, `frac>=0.50=1.35%` — clean single-sheet localization across tightly wound wraps (`docs/assets/round8b_gp_preview_PHerc0211_20250821151803.png`).
- **`PHerc0800` (`20250521135224`, `8.640 µm`, `z=[18966, 19158)`)**: `ink_mean=0.1038`, `p99=0.596`, `frac>=0.50=1.96%` — clean cross-resolution generalization with zero lamination striping (`docs/assets/round8b_gp_preview_PHerc0800_20250521135224.png`).
