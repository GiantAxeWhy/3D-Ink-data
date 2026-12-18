# 3D-Ink-data — Vesuvius Challenge · 3D Ink Detection Prize

Zero-leakage volumetric dataset builder, audited coordinate ledgers (**15,397 cubes across 11 ledgers, 0 violations**), **Heterogeneous Dual-Backbone `DINOVOL-305k v2` (4-skip) + `DINOVOL-640k v3` (3-skip) + Preserved `PointDenseHead` 3D FPN-UNet** enhanced with **Round 9 Stage 3 `ATLAS-15k@fabd0c5` multi-scroll generalization**, and rule-compliant whole-volume / z-ROI 3D inference pipeline for the **Vesuvius Challenge · 3D Ink Detection Prize** (deadline: **2027-01-10 23:59 PT**).

> **Official Submission Dossier & Frozen Weights:** See **[`SUBMISSION.md`](SUBMISSION.md)** and GitHub Release **[`v1.1-submission`](https://github.com/GiantAxeWhy/3D-Ink-data/releases/tag/v1.1-submission)** *(latest — Round 9 Stage 3 ATLAS blind-scroll champion, with initial baseline [`v1.0-submission`](https://github.com/GiantAxeWhy/3D-Ink-data/releases/tag/v1.0-submission) preserved intact)* for the full methodology write-up, complete per-volume training coordinate disclosures, SHA-256 checksums, and one-command organizer inference (`scripts/run_submission_infer.py`).

> **Zero-Leakage Guarantee:** Every training cube is streamed strictly from non-Grand-Prize scrolls and programmatically audited via `ink3d-audit` against `manifests/reserved_regions.json` (**0 violations** across all **15,397** audited cubes spanning Rounds 1–9: `v9_combined_atlas` 1,798 cubes, `v9_atlas_cal` 276 cubes, `v9_clean` 1,750 cubes, `v8b` 1,733 cubes, `v8` 1,699 cubes, `v7` 1,847 cubes, `v6` 1,773 cubes, `v5` 1,777 cubes, `v4` 916 cubes, `v3` 1,232 cubes, and `v1/v2` 596 cubes).

---

## 1. Prize Rule Compliance Matrix

| Official Rule (`scrollprize.org/prizes`) | Implementation & Enforcement |
| :--- | :--- |
| **Input crop ≤ 2.5 mm on every axis** | Hard fail-closed validator `ink3d.compliance.validate_crop_physical_size()` (`192³` = **1.798 mm @ 9.362 µm** / **1.659 mm @ 8.640 µm**; `> 2.5 mm` raises `ComplianceError`). |
| **No segmentation, mesh, or external context at inference** | `scripts/run_submission_infer.py` and `ink3d-infer` normalize each `192³` crop strictly from crop-local raw CT voxel statistics (`normalize_crop_for_dinovol`) and predict directly from raw 3D CT voxels. |
| **Adjacent crop blending exception** | Overlapping adjacent tiles (`overlap=0.50`, `tile_mode=centered`, `4× TTA`) are blended exclusively via 3D separable Gaussian weighting. |
| **Single unchanged model across all scrolls** | One frozen fixed-weight heterogeneous ensemble (**`v1.1-submission`**: `0.55 × R6 [305k v2] + 0.30 × R9C_ATLAS [305k v2] + 0.15 × 8b_ep04 [640k v3]`, `surface_gate_alpha=0.0`, **preferred recto rendering slab thickness `±1.5 voxels` / `3 voxels` total centered at `d=0`**) with identical settings across every scroll volume (`--release v1.0-submission` also preserved). |
| **Zero overlap with 13 GP reserved top-thirds** | All 13 Grand Prize volumes + `PHerc1203` `2.403 µm` sibling are strictly excluded and fail-closed in `ink3d-audit` (**0 violations** across all 11 coordinate ledgers, including pinned `Qualzz20/ATLAS-15k@fabd0c5`). |
| **Official whitelisted resources** | Uses only explicitly whitelisted Hugging Face checkpoints & datasets (`DINOVOL 305k/640k`, `Qualzz20/ATLAS-15k@fabd0c5` with `3DINK_PRIZE_ALLOWED=True`, `domenicor046/reader-v4`, `scrollprize/ink_9um`, `scrollprize/surface_m7_nnunet`). |
| **Whole-volume & z-ROI inference + coordinate ledger** | Bounded-RAM macro-block Z-slab streaming (`scripts/run_submission_infer.py --z-range Z0 Z1`, ≤ ~2 GB host RAM on full `24k × 12k × 12k` scrolls) + full audited ledgers in `manifests/training_regions_*.json`. |

---

## 2. Quick Start — Official Submission Inference (Whole Volume or `z-ROI`)

```bash
# 1. Install pure-Python/PyTorch package (no C++ compilation needed)
git clone https://github.com/GiantAxeWhy/3D-Ink-data.git
cd 3D-Ink-data
pip install -e ".[train,dev]"

# 2. Verify all 36 unit tests & zero-leakage compliance across every coordinate ledger
pytest -q
for f in manifests/training_regions_*.json; do ink3d-audit --ledger "$f"; done

# 3. Auto-download & SHA-256-verify the 3 frozen champion weights from Release v1.1-submission
python scripts/run_submission_infer.py --verify-only --pixel-size-um 9.362

# 4a. Run rule-compliant 3D inference on a specific z-ROI
python scripts/run_submission_infer.py \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr \
  --output-zarr outputs/PHerc0125_zroi_ink.zarr \
  --pixel-size-um 9.362 \
  --z-range 16257 16449

# 4b. Run rule-compliant 3D inference on a WHOLE volume (omit --z-range)
python scripts/run_submission_infer.py \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0800/volumes/20250521135224-8.640um-70keV-masked.zarr \
  --output-zarr outputs/PHerc0800_whole_ink.zarr \
  --pixel-size-um 8.640
```

---

## 3. Method Summary & Engineering Highlights

### A. Zero-Drift, Neighbor-Safe, Direct-Recto 3D Training Pipeline (Rounds 3 → 8B)
1. **Strictly Same-Volume Multi-Resolution Supervision**: Combines native `7.91 / 8.64 / 9.362 µm` Level-0 synchrotron scans (`PHerc0139`, `PHerc0841`, `PHerc0343`, `PHerc0343P`, `PHerc0172`) with same-volume `2.4 µm` OME-Zarr Pyramid Level-2 (`8.86–9.61 µm`) curated human-marked strokes (`PHercParis4`, `PHerc1667`, `PHerc0139`, `PHerc0500P2`, `PHerc0841`), holding out `PHerc0009B`, `PHerc0814`, `PHerc0306B`, and `PHerc0139/20260115000000` (`w044`) strictly for evaluation.
2. **Authoritative `UVGridMapping` (`src/ink3d/tifxyz_projector.py`)**: Preserves original `(orig_h, orig_w)` affine mapping through `downsample=2`, eliminating a reproduced `3.46`-voxel projection shift.
3. **Neighbor-Safe `surface-m7` Off-Sheet Guards**: Dilates neighboring papyrus sheets detected by `surface-m7` before finalizing `±[3.0, 5.5]`-voxel negative guards, rejecting `15%–27%` colliding guard voxels so one sheet's negative guard never suppresses real ink on adjacent wraps.
4. **Direct Differentiable Recto Supervision (`src/ink3d/losses.py`)**: Combines calibrated Focal-BCE, asymmetric Tversky (`α=0.65, β=0.35`), 3D spatial edge gradient (`0.25`), and normal-distance Gaussian weighting with differentiable `grid_sample` supervision over 4,096 floating-point recto surface points per cube (smooth-max recto BCE, within-tile stroke-vs-papyrus ranking loss, and positive normal depth-margin loss).

### B. Heterogeneous Dual-Backbone Hybrid Architecture (`src/ink3d/models/dinovol_unet3d.py`)
- **`DINOVOL-305k v2` (4-skip `/1,/2,/4,/8`, `embed_dim=288`, `MixedRoPE`, `29.76M` params)**: Excels on native `9.362 µm` and `8.640 µm` scans with strong high-frequency fidelity and minimal lamination striping.
- **`DINOVOL-640k v3` (3-skip `/1,/2,/4`, `embed_dim=480`, `AxialRoPE`, `70.59M` params)**: Delivers high global stroke coherence (`0.909` AUC on unseen human-marked Greek letters).
- Both preserve and densely evaluate pretrained `PointDenseHead` subspaces (`ink_proj`, `obj_proj`, `trunk`) with a direct residual shortcut fused into a 3D Residual FPN-UNet + raw-CT detail stem.

---

## 4. Quantitative Progression & Locked 6-Target Final Showdown

### A. Single-Pass Exact-FP32 6-Target Locked Panel Benchmark (`192³`, `centered`, `overlap=0.50`, `4× TTA`)
All machine-readable results are archived in `docs/results/round7_panel_summary.json`, `docs/results/round8_panel_summary.json`, and `docs/results/round8b_final_panel_summary.json`:

| Configuration | 6-Target Macro AUC | Macro L64 | Native L64 | Macro AP | `nat864_0009B` | `nat936_0814` | `blind864_0306B` | `curL2_0009B` | `curL2_0814` | `curNat936_w044` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Round 6/7 Incumbent (`0.55 R5 + 0.45 R6`) | `0.7204` | `0.7502` | `0.7619` | `0.6139` | `0.862/0.835` | `0.656/0.699` | `0.700/0.752` | `0.861/0.810` | `0.787/0.817` | `0.456/0.589` |
| Round 7 Panel Winner (`R6 \| gate=R7@0.50`) | `0.7665` | `0.7754` | `0.7613` | `0.6478` | `0.847/0.817` | `0.727/0.716` | `0.665/0.751` | `0.794/0.788` | `0.781/0.811` | `0.785/0.769` |
| Round 8 Panel Winner (`8r6 \| gate=8b@0.50`) | `0.7681` | `0.7610` | `0.7244` | `0.6472` | `0.832/0.786` | `0.716/0.682` | `0.624/0.706` | `0.826/0.786` | `0.811/0.837` | `0.800/0.770` |
| Round 8B `8r6_ft_ep05` Solo (`305k v2`) | `0.7586` | `0.7361` | `0.6761` | `0.6509` | `0.835/0.780` | `0.653/0.606` | `0.567/0.642` | `0.840/0.788` | **`0.848/0.850`** | **`0.809/0.750`** |
| Round 8B Dual (`0.80 R6 + 0.20 8b_ep04`, `a=0.00`) | `0.7677` | `0.7779` | `0.7657` | `0.6513` | `0.851/0.827` | `0.703/0.702` | `0.705/0.768` | `0.854/0.823` | `0.800/0.823` | `0.694/0.725` |
| **Round 9 `R9C_ATLAS` Solo (`305k v2`, Stage 3 ATLAS-15k)** | **`0.7712`** *(Solo Record!)* | `0.7724` | `0.7429` | `0.6499` | `0.837/0.795` | `0.716/0.699` | `0.644/0.735` | `0.817/0.786` | `0.806/0.843` | `0.806/0.777` |
| Preserved `v1.0-submission` (`0.44 R6 + 0.36 8r6_ft + 0.20 8b`, `a=0.00`) | **`0.7803`** | `0.7692` | `0.7373` | **`0.6688`** | `0.852/0.818` | `0.692/0.666` | `0.644/0.727` | **`0.863/0.820`** | **`0.837/0.851`** | **`0.794/0.732`** |
| **🏆 Latest `v1.1-submission` (`0.55 R6 + 0.30 R9C_ATLAS + 0.15 8b`, `a=0.00`)** | `0.7752` | **`0.7810`** *(+1.18)* | **`0.7634`** *(+2.61)* | `0.6545` | **`0.849/0.820`** | **`0.715/0.709`** *(+2.3/+4.3)* | **`0.691/0.762`** *(+4.7/+3.5)* | `0.849/0.820` | `0.806/0.834` | `0.741/0.742` |

### B. Visual Verification on Strictly Unseen Scrolls & Official Grand Prize Reserved Top-Thirds

**1. Unseen Blind Native & Flattened Greek Letters (Fixed-Scale `[0.0, 0.5]` Pure-3D Projections — Zero Segmentation Input)**

*100% Unseen Blind Native `8.640 µm` `PHerc0306B` (`blind864_0306B` — `v1.1-submission`: **`AUC=0.691 / L64=0.762`**, `+4.7/+3.5` over `v1.0`):*
![Round 9 Panel D blind864_0306B Fixed Scale](docs/assets/round9_panel_d_blind864_0306B_fixed_scale.png)

*Unseen Native `9.362 µm` `PHerc0814` (`nat936_0814` — `v1.1-submission`: **`AUC=0.715 / L64=0.709`**, `+2.3/+4.3` over `v1.0`):*
![Round 9 Panel D nat936_0814 Fixed Scale](docs/assets/round9_panel_d_nat936_0814_fixed_scale.png)

*Unseen `PHerc0814` (`curL2_0814` — legible Greek letters **“Ι Ο / Υ”**, `8r6_ft` `AUC=0.848 / L64=0.848`):*
![Round 8B curL2_0814 Fixed Scale](docs/assets/round8b_panel_curL2_0814_fixed_scale.png)

*Unseen `PHerc0009B` (`curL2_0009B` — legible Greek letters **“Α Ζ”**, `AUC=0.864–0.909`):*
![Round 7 curL2_0009B Fixed Scale](docs/assets/round7_panel_curL2_0009B_fixed_scale.png)

*Unseen Native `9.362 µm` `PHerc0139/w044` (`curNat936_w044`, up to `AUC=0.822`):*
![Round 8B curNat936_w044 Fixed Scale](docs/assets/round8b_panel_curNat936_w044_fixed_scale.png)

**2. Strictly INFERENCE-ONLY Qualitative Previews on Official 2027 Grand Prize Reserved Top-Thirds**
*(Submitted Champion triple `R6 + 8r6_ft_ep05 + 8b_ep04`, `192³`, `4× TTA`, `overlap=0.50`, `centered`; zero training/tuning; surgical 1–2 voxel single-sheet locking across `9.362 µm` & `8.640 µm`, `ink_mean = 0.099–0.104`, `p99 = 0.54–0.62`, zero air bleed)*

![Final Champion GP Preview PHerc0125](docs/assets/round8b_gp_preview_PHerc0125_20250821151825.png)
![Final Champion GP Preview PHerc0211](docs/assets/round8b_gp_preview_PHerc0211_20250821151803.png)
![Final Champion GP Preview PHerc0800](docs/assets/round8b_gp_preview_PHerc0800_20250521135224.png)

---

## 5. Verified Reserved Evaluation Regions (13 Grand Prize Scrolls)

Live-verified from `s3://vesuvius-challenge-open-data` (`manifests/reserved_regions.json`). **All 13 scrolls are strictly excluded from every training ledger (0 violations).**

| Scroll | Eval Volume ID | Pixel Size | Shape `(Z, Y, X)` | Reserved Top-Third (`z >=`) |
| :--- | :--- | ---: | :--- | ---: |
| `PHerc0125` | `20250821151825` | 9.362 µm | `[20840, 8387, 8387]` | `13893` |
| `PHerc0191` | `20250821151635` | 9.362 µm | `[18977, 8387, 8387]` | `12651` |
| `PHerc0211` | `20250821151803` | 9.362 µm | `[19416, 7948, 7948]` | `12944` |
| `PHerc0257` | `20250821151750` | 9.362 µm | `[18872, 8388, 8388]` | `12581` |
| `PHerc0268` | `20251110183117` | 8.640 µm | `[14833, 12145, 12145]` | `9888` |
| `PHerc0358` | `20250821151737` | 9.362 µm | `[14744, 7783, 7783]` | `9829` |
| `PHerc0800` | `20250521135224` | 8.640 µm | `[24298, 9867, 9867]` | `16198` |
| `PHerc0813` | `20250821151723` | 9.362 µm | `[16993, 7947, 7947]` | `11328` |
| `PHerc0826` | `20250821151701` | 9.362 µm | `[16920, 8169, 8169]` | `11280` |
| `PHerc1203` | `20250820131727` | 9.362 µm | `[18977, 6844, 6844]` | `12651` *(+ sibling 2.403 µm fully blocked)* |
| `PHerc1218` | `20250521120456` | 8.640 µm | `[23247, 7593, 7593]` | `15498` |
| `PHerc1447` | `20250521151220` | 8.640 µm | `[24297, 8343, 8343]` | `16198` |
| `PHerc1545` | `20250821151648` | 9.362 µm | `[20961, 7506, 7506]` | `13974` |

---

## 6. Repository Structure

```text
3D-Ink-data/
├── LICENSE
├── SUBMISSION.md                              # Official prize submission write-up, lineage & compliance dossier
├── pyproject.toml
├── manifests/
│   ├── reserved_regions.json                  # Live-verified shapes & top-third cutoffs for all 13 GP scrolls
│   ├── curated_native_v7_catalog.json         # Multi-domain zero-leakage catalog (native 7.91/8.64/9.36 + curated L2)
│   └── training_regions_*.json                # Complete audited coordinate ledgers (v1-v8b: 11,573 cubes, 0 violations)
├── docs/
│   ├── assets/                                # Unseen-scroll Greek letter & inference-only GP preview PNGs
│   └── results/                               # Full Round 3-8B panel benchmarks, logs & GP preview summaries
├── scripts/
│   ├── run_submission_infer.py                # One-command frozen champion inference (auto-download + SHA-256 check)
│   ├── build_round8_dataset.py                # Neighbor-safe M7-protected direct-recto 3D dataset builder
│   ├── run_round8_pipeline.py                 # Controlled Round 8 / 8B dual-backbone training pipeline
│   ├── eval_round7_panel.py                   # Single-pass exact-FP32 3-model 63-config panel evaluator
│   └── preview_gp_reserved_roi.py             # Strictly inference-only GP reserved top-thirds visual previewer
├── src/ink3d/
│   ├── compliance.py                          # Fail-closed reserved-region & <= 2.5 mm validator (`ink3d-audit`)
│   ├── tifxyz_projector.py                    # Authoritative UVGridMapping + M7 neighbor-safe guard projection
│   ├── losses.py                              # Direct differentiable recto BCE/rank/depth-margin + Tversky + edge loss
│   ├── train.py                               # BF16 + QuotaEpochSampler + EMA + multi-domain validation
│   ├── infer.py                               # Bounded-RAM whole-volume / z-ROI inference (`ink3d-infer`)
│   ├── panel_inference.py                     # Exact gate-product panel caching & censoring-aware FWHM metrics
│   ├── dinovol/                               # Pure-PyTorch vendored DINOVOL v2/v3 + pretrained PointDenseHead
│   └── models/                                # `DinovolInkUNet3D` (3-skip & 4-skip) & `InkSurfaceResUNet3D`
├── notebooks/
│   ├── Colab_Round8_Clean_DirectRecto_192.ipynb
│   └── Colab_Round8B_Final_Sprint_192.ipynb
└── tests/
    ├── test_pipeline.py
    └── test_panel_inference.py                # 27 end-to-end compliance, projection, loss, train & panel tests
```

---

## License

- Code: **MIT License**
- Derived training data, weights & coordinate manifests built from Vesuvius Challenge Open Data: **CC BY-NC 4.0**
