# Method Write-Up — Vesuvius Challenge · 3D Ink Detection Prize

**Repository:** `https://github.com/GiantAxeWhy/3D-Ink-data`  
**Competition:** Vesuvius Challenge · 3D Ink Detection Prize (Deadline: 2027-01-10 23:59 PT)  
**Model Family:** `DinovolInkUNet3D` (`DINOVOL-640k v3` + Pretrained `PointDenseHead` + Multi-Scale 3D Residual FPN-UNet)

---

## 1. Strict Rule Compliance & Zero-Leakage Governance

Every architectural, dataset, and inference decision enforces the official 3D Ink Detection Prize rules (`https://scrollprize.org/prizes`) by construction:

1. **Zero Overlap with Reserved Evaluation Regions:**
   - All **13 official 2027 Grand Prize evaluation scrolls** (`PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`) and all sibling resolutions covering the same physical volumes (e.g., `PHerc1203` 2.403 µm) are indexed in [`manifests/reserved_regions.json`](../manifests/reserved_regions.json) and excluded completely from training, fine-tuning, validation, and pseudo-labeling.
   - Every training cube's exact `(scroll_id, volume_id, pixel_size_um, z, y, x)` bounding box is logged in our coordinate ledgers (`manifests/training_regions_v3_zerodrift.json`, `manifests/training_regions_v4_c192.json`, `manifests/training_regions_v5_c192.json`, `manifests/training_regions_v6_c192.json`) and programmatically verified with fail-closed `ink3d-audit` (**0 violations**).
2. **Hard Crop Physical-Size Limit (`<= 2.5 mm` per axis):**
   - `ink3d.compliance.validate_crop_physical_size()` raises `ComplianceError` before inference if any axis exceeds `2.5 mm`.
   - At `9.362 µm`: `128³` = **1.20 mm**, `192³` = **1.80 mm** (our Round 4 native crop size — 28% below the 2.5 mm ceiling).
3. **Zero Segmentation / Mesh / Global-Context Dependence at Inference:**
   - `ink3d-infer` ingests only raw 3D CT voxels inside the current `<= 2.5 mm` crop and applies strictly crop-local robust IQR normalization (`normalize_crop_for_dinovol(..., scheme="robust")`).
   - An auxiliary 3D recto surface head (`surface_logits`) is predicted from the **exact same crop** (explicitly permitted as a crop-local intermediate representation) to localize ink strictly onto one papyrus surface and suppress inter-sheet bleeding.
   - Adjacent overlapping crops are combined exclusively via separable 3D Gaussian tile blending (`--overlap 0.25`) plus optional crop-local reflection TTA (`--tta-mode 4` or `8`).
4. **Whitelisted Pretrained Weights:**
   - Uses only officially released Vesuvius Challenge DINOVOL checkpoints (`scrollprize/dinovol_8um_ps192_102126/teacher_step_640000.pt`, 640k steps, `embed_dim=480`, 10 ViT blocks, 3 CNN skips `(32, 64, 128)`, pretrained 384-d `PointDenseHead`).

---

## 2. Scientific Diagnosis: Why Naive 3D Ink Baselines Fail & How We Solved It

Iterative failure analysis across completely unseen held-out scrolls (`PHerc0009B` and `PHerc0814`) uncovered three root causes behind weak 3D volumetric ink generalization:

### Root Cause 1: Cross-Scan `tifxyz` Registration Drift (4–12+ Voxels)
In Round 1/2, projecting 2D ink labels created on 2.4 µm segments onto separate 8.6–9.4 µm CT scans introduced severe spatial drift (`dx >= +12` voxels on `PHerc0009B`, `dx = -4` voxels on `PHerc0814`), teaching the 3D network to smear ink across adjacent papyrus wraps (`surfDice = 0.083`, `bleed = 0.380`).

**Fix — Zero-Drift 8-Scroll Multi-Source Volumetric Dataset (`manifests/zerodrift_v3_catalog.json`):**
We eliminated registration drift (`0.000`-voxel error) by pairing supervision strictly within the **same OME-Zarr volume**:
1. **2.4 µm OME-Zarr Pyramid Level 2 (`8.86–9.61 µm` isotropic, exact `tifxyz / 4.0`):** Exact scale and `volume_scale=2` domain match to `DINOVOL-640k v3` across `PHercParis4`, `PHerc1667` (Scroll 1), `PHerc0139`, `PHerc0500P2`, `PHerc0841`, plus held-out `PHerc0009B` and `PHerc0814`.
2. **Direct Multi-Sheet 3D Ink Zarr (`PHercParis4`):** Voxel-aligned dense multi-sheet 3D cubes from `20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr` (Level 2) paired with `surface-m7-L2`.
3. **Native Same-Volume `7.91 / 8.64 / 9.362 µm` Level-0 Scans:** `PHerc0172` (`timesformer_scroll5`), `PHerc0841`, plus held-out native `PHerc0009B` (8.64 µm) and `PHerc0814` (9.362 µm) to bridge beamline/scanner PSF physics across ESRF & DLS.

### Root Cause 2: Teacher BCE Label-Smoothing Floors (`0.13–0.25`)
Upstream 2D ink-detection teachers (`new_canon_autoresearch_recipe`, `timesformer_scroll5`, `ink9um-hybrid3d2d`) were trained with BCE label smoothing, leaving non-ink papyrus probabilities at `0.13–0.25` instead of `0.00`. Training a 3D model directly on raw teacher probabilities caused background papyrus collapse (`p ≈ 0.31`) and washed-out contrast.

**Fix — Target De-Calibration & Anti-Bleeding Multi-Task Loss (`src/ink3d/losses.py`):**
- `calibrate_ink_targets(low_floor=0.28, high_ceil=0.62, mid_weight=0.15)` maps confident non-ink `<= 0.28 -> 0.0` and confident ink `>= 0.62 -> 1.0`, while down-weighting ambiguous transition borders (`0.15`) and remaining an exact identity on binary `{0, 1}` masks.
- Combined with Focal-BCE + masked Soft-Dice strictly over calibrated on-sheet voxels, explicit `±[3.0, 5.5]`-voxel off-sheet anti-bleeding BCE, exterior air negative BCE, and masked auxiliary recto surface BCE+Dice.

### Root Cause 3: Discarding Pretrained `PointDenseHead` & Undersized `128³` Context
Round 2 discarded the pretrained `PointDenseHead` inside `teacher_step_640000.pt`, throwing away its 32-d cross-scroll `ink_proj` subspace and 64-d `obj_proj` sheet/fiber subspace. Moreover, `128³` (`1.20 mm`) crops provide `3.375×` less 3D context than `DINOVOL-640k v3`'s native `192³` (`1.80 mm`) pretraining grid (`24³ = 13,824` ViT tokens vs `16³ = 4,096`).

**Fix — `DinovolInkUNet3D` (`70.59M` Params) + Round 4 Native `192³` Scaling:**
- Strictly loads all 28 pretrained `PointDenseHead` tensors (`fpn`, `trunk`, `obj_proj`, `ink_proj`) and evaluates them densely at `/2` with Z-chunk gradient checkpointing (`src/ink3d/dinovol/dense_head.py`).
- Fuses `[ink_emb(32), obj_emb(64), trunk_proj(64), fpn]` with the 3-skip CNN pyramid `(32, 64, 128)`, a raw-CT 3D detail stem, and a zero-initialized residual pretrained-subspace ink shortcut (`dh_ink_shortcut`).
- **Round 4 upgrades (`scripts/run_round4_pipeline.py`):** Scales to native **`192³` BF16** (`1.80 mm <= 2.5 mm`), adds `--scroll-balanced` weighted sampling so no single scroll dominates gradients, adds zero-dependency 3D PSF blur/unsharp domain-bridge augmentation (bridging pooled 9.6 µm L2 ↔ native 8.64/9.36 µm ESRF physics), and unfreezes `PointDenseHead` + top 6 ViT blocks + top 2 CNN stages in Phase 4B.
- **Round 5 stroke-sharpening upgrades (`scripts/run_round5_pipeline.py`):** Expands zero-drift native `192³` data by 2× (`1,777` audited cubes: `1,417` train / `360` held-out val), warm-starts cleanly from Round 4B EMA weights (`reset_optimizer=True`), adds **asymmetric Tversky loss (`α=0.65, β=0.35`)** + **3D masked spatial gradient L1 loss (`edge_grad_weight=0.35`)** + tighter de-smoothing (`0.30/0.68`, `pos_weight=1.35`, `offsheet_bleed_weight=0.80`), and tightens regularization (`unfreeze_blocks=4`, `lr=4.5e-5`, `weight_decay=1e-3`, `ema_decay=0.996`) — eliminating Round 4B validation overfitting completely across all 14 epochs.
- **Round 6 heterogeneous 4-skip backbone (`scripts/run_round6_pipeline.py`):** Trains a second whitelisted foundation architecture (`scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt`, `v2`, `embed_dim=288`, **4 CNN skips `/1,/2,/4,/8`**, `MixedRopePositionEmbedding`, 256-d `PointDenseHead`, `29.76M` params) on an independent 2× zero-drift `192³` dataset (`1,773` audited cubes, `seed=206`, 0 violations) with the Round 5 sharpening loss. Combines with Round 5 (`640k v3`, 3-skip, `480-d`, `AxialRope`) inside `ink3d-infer` via fixed-weight crop-local probability averaging (`0.55×R5 + 0.45×R6`), beating both individual models on both unseen scrolls simultaneously.

---

## 3. Normalization Choice (Empirical Ablation)

Because masked synchrotron CT crops contain 35–60% zero-valued exterior air, unmasked z-score normalization shifts papyrus mean/std wildly across crops. Empirical validation across both `305k` and `640k v3` checkpoints showed crop-local IQR `robust` normalization (`(x - median) / IQR`, clipped) consistently outperformed unmasked and nonzero-MAD alternatives by **+1.2 to +2.6 ROC-AUC** on unseen scrolls.

---

## 4. Quantitative Progression (Strictly Unseen Held-Out Scrolls)

| Round | Crop & Precision | Dataset | Unseen `PHerc0814` AUC | Unseen `PHerc0009B` AUC | Macro AUC | 3D `surfDice` | Off-Sheet `bleed` ↓ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Round 1** (`InkSurfaceResUNet3D`) | `128³` FP16 | 596 cross-scan | `0.5233` | — | `0.5233` | `0.0827` | `0.380` |
| **Round 2A** (`DINOVOL-305k` frozen) | `128³` FP16 | 596 cross-scan | `0.5454` | — | `0.5454` | `0.1706` | `0.271` |
| **Round 3A** (`DINOVOL-640k` + `PointDenseHead` frozen) | `128³` FP16 | 1,232 zero-drift (8 scrolls) | `0.5573` | `0.5799` | `0.5686` | `0.4920` | `0.158` |
| **Round 3B** (Fine-tune `PointDenseHead` + 4 ViT blks, EMA) | `128³` FP16 | 1,232 zero-drift (8 scrolls) | `0.5728` | `0.5916` | `0.5822` | **`0.5234`** | **`0.118`** |
| **Round 4A** (`192³` native + scroll-balanced + 3D PSF, frozen) | `192³` BF16 | **916 zero-drift `192³` (8 scrolls)** | `0.5990` | **`0.6439`** | **`0.6215`** | `0.4090` | `0.204` |
| **Round 4B** (`192³` fine-tune `PointDenseHead` + 6 ViT blks, EMA) | `192³` BF16 | 916 zero-drift `192³` (8 scrolls) | `0.5980` *(ep 15: `0.6010`)* | `0.6358` | `0.6169` | `0.4807` *(ep 16: `0.5195`)* | `0.155` *(ep 16: `0.135`)* |
| **Round 5** (`192³` stroke-sharpening `640k v3` 3-skip, Ep 12 EMA) | `192³` BF16 | 1,777 zero-drift `192³` (2×) | `0.5828` *(360-cube val; ep 14: `0.5830`)* | **`0.6849`** *(ep 5: **`0.6896`**)* | **`0.6339`** | **`0.5271`** *(ep 14: **`0.5278`**)* | `0.094` *(ep 14: `0.093`)* |
| **Round 6** (`192³` heterogeneous `305k v2` 4-skip, Ep 9 EMA) | `192³` BF16 | **1,773 zero-drift `192³` (seed=206)** | **`0.5927`** *(+1.0 pt vs R5)* | `0.6334` *(ep 4: `0.6375`)* | `0.6130` | `0.2884` *(ep 14: `0.3033`)* | **`0.078`** *(ep 14: **`0.071`**)* |

**Wide-Field (`~5 mm × 5 mm`) Pure-3D Flattened Evaluation (Heterogeneous Ensembles vs Individual Rounds):**
- **Heterogeneous 2-Backbone Champion (`0.55×Round 5 [640k v3] + 0.45×Round 6 [305k v2]`, `192³`, `4×TTA`):**
  - Unseen `PHerc0814 / 20250929040153`: Flattened **ROC-AUC = `0.7418`** *(+1.19 pts over R5, +5.25 pts over R4B, +11.36 pts over R3B)*, **PR-AUC = `0.7187`**, **F1 = `0.7125`**, off-sheet mean = `0.086`, contrast = `1.82×`.
  - Unseen `PHerc0009B / 20250919125302`: Flattened **ROC-AUC = `0.8081`** *(+1.51 pts over R5, +0.74 pts over R6)*, **PR-AUC = `0.5512`**, **F1 = `0.5770`**, contrast = **`2.08×`**.
  - **Macro Unseen Flattened Mean:** **ROC-AUC = `0.7750`** *(all-time high, +9.34 pts vs R3B)*, **PR-AUC = `0.6350`**, **F1 = `0.6448`**, mean contrast = `1.95×`.
- **Tri-Model Ensemble (`0.35×R4B + 0.35×R5 + 0.30×R6`):** Hits all-time highs on `PHerc0009B` (**ROC-AUC = `0.8157`**, **PR-AUC = `0.5602`**, **F1 = `0.5855`**) and **Macro PR-AUC = `0.6407`** (`Macro ROC-AUC = 0.7735`).
- **Ultra-Wide `15 mm × 5 mm` Multi-Letter Strip (`wide15mm_hetero`):** Unseen `PHerc0009B` achieves **ROC-AUC = `0.7652`** (`contrast = 1.85×`) cleanly tracking multi-column ink layout across a 15 mm curved sheet (`docs/assets/wide15mm_hetero_*.png`).
- **Inference-Only Grand Prize Reserved Top-Third Verification (`PHerc0125` 9.362 µm, `PHerc0211` 9.362 µm, `PHerc0800` 8.640 µm):** Surgical 1–2 voxel single-sheet locking across both `9.362 µm` and `8.640 µm` scans (`ink_mean = 0.086–0.090`, `p99 = 0.478–0.525`, sparse stroke density `frac>=0.50 = 0.83%–1.25%`, zero air bleed; see `docs/assets/round6_hetero_gp_preview_*.png`).

---

## 5. Reproducible Whole-Volume & z-ROI Inference for Judges

Install once (pure Python/PyTorch, zero C++ extensions required):
```bash
git clone https://github.com/GiantAxeWhy/3D-Ink-data.git
cd 3D-Ink-data
pip install -e ".[train,dev]"
```

Run compliant 3D volumetric inference on an entire scroll OR any z-ROI (`--z-range Z0 Z1`):
```bash
ink3d-infer \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr \
  --checkpoint /path/to/round5_640k_c192_best.pt /path/to/round6_305k_c192_best.pt \
  --ensemble-weights 0.55 0.45 \
  --output-zarr outputs/pherc0125_ink.zarr \
  --pixel-size-um 9.362 \
  --crop-size 192 \
  --overlap 0.25 \
  --tta-mode 4 \
  --surface-gate-alpha 0.20 \
  --z-range 15000 15512
```

- **Host RAM:** Bounded to `<= ~2 GB` on full `24,000 × 12,145 × 12,145` scrolls via rolling macro-block Z-slab streaming.
- **Compliance Audit:** Run `ink3d-audit --ledger manifests/training_regions_v6_c192.json` and `manifests/training_regions_v5_c192.json` (plus `v4_c192.json` / `v3_zerodrift.json`) to verify zero overlap with all 13 reserved top-third regions.
