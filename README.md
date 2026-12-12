# 3D-Ink-data — Vesuvius Challenge · 3D Ink Detection Prize

Zero-leakage volumetric dataset builder, audited coordinate ledgers, **Hybrid DINOVOL-640k v3 + Pretrained `PointDenseHead` 3D FPN-UNet**, and rule-compliant whole-volume / z-ROI 3D inference pipeline for the **Vesuvius Challenge · 3D Ink Detection Prize** (deadline: **2027-01-10 23:59 PT**).

> **Zero-Leakage Guarantee:** Every training cube is streamed strictly from **8 non-Grand-Prize scrolls** (`PHercParis4`, `PHerc1667`, `PHerc0139`, `PHerc0500P2`, `PHerc0172`, `PHerc0841`, plus held-out validation scrolls `PHerc0009B` and `PHerc0814`) and programmatically audited via `ink3d-audit` against `manifests/reserved_regions.json` (**0 violations** across all **1,773 Round 6 `192³` cubes**, **1,777 Round 5 `192³` cubes**, 916 Round 4 `192³` cubes, 1,232 `128³` zero-drift cubes, and 596 baseline cubes).

---

## 1. Prize Rule Compliance Matrix

| Official Rule (`scrollprize.org/prizes`) | Implementation & Enforcement |
| :--- | :--- |
| **Input crop ≤ 2.5 mm on every axis** | Hard fail-closed validator `ink3d.compliance.validate_crop_physical_size()` (`128³` = 1.20 mm, `192³` = 1.80 mm, `256³` = 2.40 mm at 9.362 µm; `> 2.5 mm` raises `ComplianceError`). |
| **No segmentation, mesh, or external context at inference** | `ink3d-infer` normalizes each crop strictly with crop-local voxel statistics (`normalize_crop_for_dinovol`) and predicts directly from raw 3D CT voxels. |
| **Crop-local intermediate predictions permitted** | `DinovolInkUNet3D` predicts an auxiliary 3D recto surface head (`surface_logits`) from the **exact same crop** to localize ink onto a single papyrus sheet and suppress inter-sheet bleeding. |
| **Adjacent crop blending exception** | `ink3d-infer` blends overlapping adjacent tiles exclusively via 3D separable Gaussian weighting (`--overlap 0.25`). |
| **Single unchanged model across all scrolls** | One fixed EMA checkpoint (or fixed-weight crop-local heterogeneous 2-backbone ensemble `0.55×640k + 0.45×305k`) + identical inference config applied to every scroll volume. |
| **Zero overlap with 13 GP reserved top-thirds** | All 13 Grand Prize volumes + sibling scans (`PHerc1203` 2.403 µm) are excluded from `manifests/zerodrift_v3_catalog.json` and fail-closed in `ink3d-audit`. |
| **Official DINOVOL exception** | Uses explicitly whitelisted Hugging Face DINOVOL checkpoints (`scrollprize/dinovol_8um_ps192_102126/teacher_step_640000.pt`, `scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt`). |
| **Whole-volume & z-ROI inference + coordinate ledger** | Macro-block Z-slab streaming (`ink3d-infer --z-range Z0 Z1`, ≤ ~2 GB host RAM on full 24k×12k×12k scrolls) + audited `manifests/training_regions_v5_c192.json` (`1,777` cubes) & `training_regions_v6_c192.json` (`1,773` cubes, 0 violations). |

---

## 2. Method Summary & Engineering Highlights

### A. Zero-Drift 8-Scroll 8–9.6 µm Volumetric Dataset (`1,232` Audited Cubes)
Cross-scan `tifxyz` registration between 2.4 µm and separate 8.6–9.4 µm scans introduced 4–12+ voxel drift in our Round 1/2 baseline. Round 3 eliminates registration drift completely (`0.000`-voxel error) by combining three strictly same-volume, non-GP supervision sources (`manifests/zerodrift_v3_catalog.json`):

1. **Same-Volume 2.4 µm OME-Zarr Pyramid Level 2 (`8.86–9.61 µm` isotropic, `tifxyz / 4.0`)**: Exact resolution & `volume_scale=2` domain match to DINOVOL pretraining across `PHercParis4`, `PHerc1667` (Scroll 1), `PHerc0139`, `PHerc0500P2`, `PHerc0841`, plus held-out `PHerc0009B` & `PHerc0814`.
2. **Direct April-2026 Multi-Sheet 3D Ink Zarr (`PHercParis4`)**: 233 voxel-aligned dense multi-sheet 3D cubes from `20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr` (Level 2) paired with `surface-m7-L2`.
3. **Same-Volume Native `7.91 / 8.64 / 9.362 µm` Scans (Level 0)**: `PHerc0172` (`timesformer_scroll5`, 150 cubes), `PHerc0841`, plus held-out native `PHerc0009B` (8.64 µm) & `PHerc0814` (9.362 µm) to bridge synchrotron scan physics across ESRF & DLS.

### B. Hybrid `DINOVOL-640k v3` + Pretrained `PointDenseHead` + 3D FPN-UNet (`70.59M` Params)
- Pure-PyTorch loader (`src/ink3d/dinovol/`) with zero C++ (`vc_reader`) dependencies; compatible with both 3-skip (`dinovol_8um_ps192_102126`, 640k steps, `embed_dim=480`) and 4-skip (`dinovol_ps8_9.6um_101626`, 305k steps, `embed_dim=288`) whitelisted checkpoints.
- **Preserves Pretrained `PointDenseHead` (`src/ink3d/dinovol/dense_head.py`)**: Strictly loads all 28 pretrained tensors (`fpn`, `trunk`, `obj_proj` 64-d sheet/fiber subspace, and `ink_proj` 32-d cross-scroll semantic ink subspace), evaluates densely at `/2` with Z-chunk gradient checkpointing (`5.22 GB` peak VRAM during Phase 3B fine-tuning on an 8 GB RTX 2060 SUPER), and fuses into a 3D Residual FPN-UNet + raw-CT local detail stem with a direct pretrained-subspace residual shortcut.

### C. Label-Smoothing De-Calibration, Asymmetric Tversky & 3D Edge-Sharpening Loss (`src/ink3d/losses.py`)
- Source 2D teacher maps trained with BCE label smoothing exhibit non-ink floors of `0.13–0.25`. `calibrate_ink_targets()` rescales `<= 0.30 -> 0.0` and `>= 0.68 -> 1.0` while down-weighting transition edges (`0.12`), preventing background probability collapse while remaining exact for binary `0/1` masks.
- **Round 5 Stroke-Sharpening Upgrade**: Combines calibrated Focal-BCE (`pos_weight=1.35`) + **asymmetric Tversky (`α=0.65, β=0.35`, penalizing intra-letter false positives 1.86× harder)** + **3D masked spatial gradient L1 loss (`edge_grad_weight=0.35`)** + strong `±[3.0, 5.5]`-voxel off-sheet anti-bleeding BCE (`0.80`), exterior air negative BCE (`0.35`), and masked auxiliary recto surface BCE+Dice (`0.55`).

---

## 3. Experimental Progression (Strictly Unseen Held-Out Scrolls)

All evaluations below were run strictly on completely unseen held-out scrolls (`PHerc0814` and `PHerc0009B`; **360 native `192³` cubes** in Round 5, **192 `192³` cubes** in Round 4, **240 `128³` cubes** in Round 3; results archived in `docs/results/`):

| Round & Architecture | Crop & Dataset | Unseen `PHerc0814` AUC | Unseen `PHerc0009B` AUC | Macro AUC | 3D Recto `surfDice` | Off-Sheet `bleed` ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Round 1**: `InkSurfaceResUNet3D` (scratch, 80 ep) | `128³` · 596 cross-scan | `0.5233` | — | `0.5233` | `0.0827` | `0.380` |
| **Round 2A**: `DINOVOL-305k` frozen + UNet (30 ep) | `128³` · 596 cross-scan | `0.5454` | — | `0.5454` | `0.1706` | `0.271` |
| **Round 3A**: `DINOVOL-640k v3` + `PointDenseHead` frozen | `128³` · 1,232 zero-drift | `0.5573` | `0.5799` | `0.5686` | `0.4920` | `0.158` |
| **Round 3B**: Fine-tune `PointDenseHead` + 4 ViT blks (EMA) | `128³` · 1,232 zero-drift | `0.5728` *(ep 19: `0.5778`)* | `0.5916` *(ep 5: `0.5941`)* | `0.5822` | `0.5234` | `0.118` |
| **Round 4A**: Native `192³` BF16 + scroll-balanced + 3D PSF (frozen) | `192³` · 916 zero-drift | `0.5990` | `0.6439` | `0.6215` | `0.4090` | `0.204` |
| **Round 4B**: Native `192³` Fine-tune `PointDenseHead` + 6 ViT blks (EMA) | `192³` · 916 zero-drift | `0.5980` *(ep 15: `0.6010`)* | `0.6358` | `0.6169` | `0.4807` *(ep 16: `0.5195`)* | `0.155` *(ep 16: `0.135`)* |
| **Round 5**: Stroke-Sharpening Tversky + 3D Edge Grad (`640k v3` 3-skip EMA, Ep 12) | `192³` · 1,777 zero-drift (2×) | `0.5828` *(360-cube val; ep 14: `0.5830`)* | **`0.6849`** *(ep 5: **`0.6896`**)* | **`0.6339`** | **`0.5271`** *(ep 14: **`0.5278`**)* | `0.094` *(ep 14: `0.093`)* |
| **Round 6**: Heterogeneous `DINOVOL-305k v2` 4-skip (`288-d`, MixedRoPE, Ep 9 EMA) | **`192³` · 1,773 zero-drift (seed=206)** | **`0.5927`** *(beats R5 by +1.0 pt!)* | `0.6334` *(ep 4: `0.6375`)* | `0.6130` | `0.2884` *(ep 14: `0.3033`)* | **`0.078`** *(ep 14: **`0.071`**)* |

### Wide-Field (`~5 mm × 5 mm`) Pure-3D Flattened Surface Evaluation (Rounds 3B → 6 & Heterogeneous Fixed Ensembles)

| Model / Fixed Ensemble | Unseen `PHerc0009B` (AUC / PR-AUC / F1) | Unseen `PHerc0814` (AUC / PR-AUC / F1) | **Macro Unseen ROC-AUC** | **Macro PR-AUC** | **Macro F1** | Mean Contrast |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| Round 3B (`128³` `640k v3`) | `0.7350 / 0.4711 / 0.5230` | `0.6282 / 0.6189 / 0.6791` | `0.6816` | `0.5450` | `0.6011` | `1.61×` |
| Round 4B (`192³` `640k v3`) | `0.8116 / 0.5553 / 0.5823` | `0.6893 / 0.6908 / 0.6955` | `0.7505` | `0.6231` | `0.6389` | `1.80×` |
| Round 5 (`192³` `640k v3` sharp, 4×TTA) | `0.7930 / 0.5077 / 0.5690` | `0.7299 / 0.7263 / 0.6997` | `0.7615` | `0.6170` | `0.6344` | **`2.07×`** |
| Round 6 (`192³` `305k v2` 4-skip, 4×TTA) | `0.8007 / 0.5573 / 0.5703` | `0.6920 / 0.6690 / 0.6482` | `0.7464` | `0.6132` | `0.6093` | `1.77×` |
| **Hetero 2-Backbone (`0.55×R5 + 0.45×R6`) — Champion** | `0.8081 / 0.5512 / 0.5770` | **`0.7418` / `0.7187` / `0.7125`** | **`0.7750`** *(+9.34 vs R3B!)* | `0.6350` | **`0.6448`** | `1.95×` |
| **Tri-Model (`0.35×R4B + 0.35×R5 + 0.30×R6`)** | **`0.8157` / `0.5602` / `0.5855`** | `0.7313 / 0.7211 / 0.7025` | **`0.7735`** | **`0.6407`** | `0.6440` | `1.89×` |

### Visual Verification on Strictly Unseen Scrolls & Official Grand Prize Reserved Top-Thirds (Inference-ONLY)

**1. Champion Heterogeneous 2-Backbone Ensemble (`0.55×R5 [640k v3] + 0.45×R6 [305k v2]`, `192³`, `4×TTA, overlap=0.50`) — 5 mm Unseen Flattened Evaluation**

![Hetero Ensemble 192^3 Wide Flattened PHerc0009B](docs/assets/ens_r5_r6_hetero_0009B_PHerc0009B_flattened_letters.png)
![Hetero Ensemble 192^3 Wide Flattened PHerc0814](docs/assets/ens_r5_r6_hetero_0814_PHerc0814_flattened_letters.png)

**2. Ultra-Wide `15 mm × 5 mm` (`1536×512`) Multi-Letter Strip on Strictly Unseen `PHerc0009B` (`AUC=0.765`, `contrast=1.85×`)**

![Hetero Ensemble 15mm Strip PHerc0009B](docs/assets/wide15mm_hetero_0009B_PHerc0009B_flattened_letters.png)

**3. Strictly INFERENCE-ONLY Qualitative Previews on Official 2027 Grand Prize Reserved Top-Thirds** *(never used in training or tuning; zero segmentation/mesh input; identical fixed heterogeneous `0.55×R5 + 0.45×R6` weights across `9.362 µm` & `8.640 µm` scans — surgical 1–2 voxel single-sheet locking, `ink_mean = 0.086–0.090`, `frac>=0.50 = 0.83%–1.25%`, zero air bleed)*

![Hetero GP Reserved Preview PHerc0125](docs/assets/round6_hetero_gp_preview_PHerc0125_20250821151825.png)
![Hetero GP Reserved Preview PHerc0211](docs/assets/round6_hetero_gp_preview_PHerc0211_20250821151803.png)
![Hetero GP Reserved Preview PHerc0800](docs/assets/round6_hetero_gp_preview_PHerc0800_20250521135224.png)

**3. Native `192³` 3D Cross-Sectional Multi-Sheet Localization (`PHerc0009B` & `PHerc0814`)**

![Round 4A 192^3 3D Slices PHerc0009B](docs/assets/eval_round4a_c192_PHerc0009B_3d.png)
![Round 4A 192^3 3D Slices PHerc0814](docs/assets/eval_round4a_c192_PHerc0814_3d.png)

---

## 4. Verified Reserved Evaluation Regions (13 Grand Prize Scrolls)

Live-verified from `s3://vesuvius-challenge-open-data` (`manifests/reserved_regions.json`). **All 13 scrolls are strictly excluded from training.**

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

## 5. Quick Start (Local GPU or Google Colab A100/H100)

Open [`notebooks/Colab_3D_Ink_Pipeline.ipynb`](notebooks/Colab_3D_Ink_Pipeline.ipynb) directly in Google Colab (supports scaling `--crop-size 192` native DINOVOL crop size on A100/H100), or run via CLI:

```bash
# 1. Install pure-Python/PyTorch package (no C++ compilation needed)
pip install -e ".[train,dev]"

# 2. Run unit tests & fail-closed compliance audits on both coordinate ledgers
pytest -q
ink3d-audit --ledger manifests/training_regions_v3_zerodrift.json
ink3d-audit --ledger manifests/training_regions_used.json

# 3. Download officially whitelisted DINOVOL-640k v3 checkpoint (643 MB)
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('scrollprize/dinovol_8um_ps192_102126', 'teacher_step_640000.pt', local_dir='pretrained/dinovol_8um_ps192'))"

# 4. Build zero-drift 8-scroll 3D dataset (~1,232 cubes) and train Phase 3A -> Phase 3B
python scripts/run_round3_dinovol640k.py \
  --work-dir . \
  --dinovol-ckpt pretrained/dinovol_8um_ps192/teacher_step_640000.pt \
  --epochs-3a 15 \
  --epochs-3b 20 \
  --unfreeze-blocks 4

# 5. Run rule-compliant whole-volume or z-ROI 3D inference on any 8-9.6 um scroll
ink3d-infer \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr \
  --checkpoint checkpoints/dinovol640k_v3_phase3b_finetune/best.pt \
  --output-zarr outputs/pherc0814_zroi_ink.zarr \
  --pixel-size-um 9.362 \
  --crop-size 128 \
  --overlap 0.25 \
  --z-range 3500 4000 \
  --surface-gate-alpha 0.20

# 6. Judge-aligned 3D-to-2D flattened letter readability & anti-bleeding evaluation
python scripts/eval_flattened_letters.py \
  --catalog manifests/zerodrift_v3_catalog.json \
  --checkpoint checkpoints/dinovol640k_v3_phase3b_finetune/best.pt \
  --scroll-id PHerc0009B \
  --volume-id 20250820154339 \
  --segment-index 7 \
  --uv-window-9um 512 \
  --surface-gate-alpha 0.20
```

---

## 6. Repository Structure

```text
3D-Ink-data/
├── LICENSE
├── pyproject.toml
├── manifests/
│   ├── reserved_regions.json               # Live-verified shapes & top-third cutoffs for all 13 GP scrolls
│   ├── training_catalog.json               # 9 zero-leakage scrolls & 276 vetted tifxyz+ink pairs
│   ├── zerodrift_v3_catalog.json           # 11 strictly same-volume zero-drift sources across 8 scrolls
│   ├── training_regions_used.json          # Audited Round 1/2 coordinate ledger (596 cubes, 0 violations)
│   └── training_regions_v3_zerodrift.json  # Audited Round 3 zero-drift coordinate ledger (1,232 cubes, 0 violations)
├── docs/
│   ├── assets/                             # Unseen-scroll 3D slice & wide-field flattened evaluation PNGs
│   └── results/                            # Machine-readable Round 3A/3B & per-volume TTA benchmark JSONs
├── scripts/
│   ├── build_catalog_from_metadata.py      # Rebuilds reserved & training manifests from live S3 metadata
│   ├── build_zerodrift_v3_catalog.py       # Generates strictly same-volume zero-drift catalog
│   ├── build_zerodrift_v3_dataset.py       # Multi-threaded compact-segment + direct ink3d cube builder
│   ├── run_round3_dinovol640k.py           # End-to-end Round 3 zero-drift + Phase 3A/3B training & eval
│   ├── eval_flattened_letters.py           # 3D->2D flattened recto readability & ±4.5 vox anti-bleeding eval
│   └── eval_round3_breakdown.py            # Per-volume (L2 vs native 9 um) + 4x 3D-flip TTA evaluator
├── src/ink3d/
│   ├── compliance.py                       # Fail-closed reserved-region & <= 2.5 mm validator (`ink3d-audit`)
│   ├── zarr_io.py                          # OME-Zarr S3/HTTPS/local I/O (Zarr v2 & v3) + proxy support
│   ├── tifxyz_projector.py                 # Memory-efficient 2D->3D normal-aware ink + anti-bleed splatting
│   ├── losses.py                           # Label-smoothing de-calibration + Focal-BCE/Dice + anti-bleed loss
│   ├── train.py                            # FP16/BF16 + differential LR + EMA + multi-scroll val (`ink3d-train`)
│   ├── infer.py                            # Low-RAM macro-block whole-volume / z-ROI inference (`ink3d-infer`)
│   ├── dinovol/                            # Pure-PyTorch vendored DINOVOL v2/v3 + pretrained PointDenseHead
│   └── models/                             # `DinovolInkUNet3D` (70.59M) & `InkSurfaceResUNet3D`
├── notebooks/
│   └── Colab_3D_Ink_Pipeline.ipynb         # One-click Colab A100/H100 notebook (128^3 / 192^3 scale-up)
└── tests/
    └── test_pipeline.py                    # 7 end-to-end compliance, projection, dense-head, train & infer tests
```

---

## License

- Code: **MIT License**
- Derived training data & coordinate manifests built from Vesuvius Challenge Open Data: **CC BY-NC 4.0**
