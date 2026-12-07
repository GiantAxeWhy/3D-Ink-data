# 3D-Ink-data — Vesuvius Challenge 3D Ink Detection Prize

Zero-leakage volumetric dataset builder, coordinate compliance ledger, multi-task 3D model, and whole-volume / z-ROI inference pipeline for the **Vesuvius Challenge · 3D Ink Detection Prize** (deadline: **2027-01-10 23:59 PT**).

> **Zero-Leakage Guarantee:** Every training cube is streamed strictly from non-Grand-Prize scrolls and audited programmatically against `manifests/reserved_regions.json` (which records the live-verified voxel shapes and reserved top-third z-ranges of all 13 2027 Grand Prize 8–9 µm volumes plus sibling scans).

---

## 1. Prize Rule Compliance Checklist

| Official Rule (`scrollprize.org/prizes`) | How This Repo Enforces It |
| :--- | :--- |
| **Input crop ≤ 2.5 mm on every axis** | Hard check in `ink3d.compliance.validate_crop_physical_size()` (`128³` = 1.20 mm, `192³` = 1.80 mm, `256³` = 2.40 mm at 9.362 µm; `> 2.5 mm` raises `ComplianceError`). |
| **No segmentation, mesh, or external context during inference** | `ink3d-infer` normalizes each crop strictly via crop-local percentiles (`normalize_crop_percentile`) and predicts directly from CT voxels. |
| **Intermediate crop-local predictions permitted** | `InkSurfaceResUNet3D` predicts an auxiliary 3D recto surface head from the **same crop** to keep ink sharply localized to a single papyrus sheet without inter-sheet bleeding. |
| **Adjacent overlap blending exception** | `ink3d-infer` blends overlapping adjacent crops exclusively via 3D Gaussian-weighted tiling (`--overlap 0.25`). |
| **Single unchanged model across all scrolls** | One fixed checkpoint + inference config applied identically across all evaluation scrolls. |
| **Zero overlap with 13 GP top-third reserved regions** | `manifests/training_catalog.json` excludes all 13 Grand Prize scrolls; `ink3d-audit` fails closed on any violation in `manifests/training_regions_used.json`. |
| **DINOVOL exception** | Officially whitelisted 8–9.6 µm Hugging Face DINOVOL checkpoints (`scrollprize/dinovol_ps8_9.6um_101626`, `scrollprize/dinovol_8um_ps192_102126`) are cataloged for optional Stage-2 distillation. |
| **Whole-volume & z-ROI inference script + coordinate ledger** | Provided via `ink3d-infer --z-range Z0 Z1` (macro-block Z-slab streaming keeps CPU RAM ≤ ~2 GB on full 24k×12k×12k scrolls) and `manifests/training_regions_used.json`. |

---

## 2. Verified Reserved Evaluation Regions (13 Grand Prize Scrolls)

Live-verified from `s3://vesuvius-challenge-open-data` (`manifests/reserved_regions.json`). **All 13 scrolls are excluded from training by default.**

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
| `PHerc1203` | `20250820131727` | 9.362 µm | `[18977, 6844, 6844]` | `12651` *(+ sibling 2.403 µm scan fully blocked)* |
| `PHerc1218` | `20250521120456` | 8.640 µm | `[23247, 7593, 7593]` | `15498` |
| `PHerc1447` | `20250521151220` | 8.640 µm | `[24297, 8343, 8343]` | `16198` |
| `PHerc1545` | `20250821151648` | 9.362 µm | `[20961, 7506, 7506]` | `13974` |

---

## 3. Zero-Leakage Training Data Sources (`manifests/training_catalog.json`)

Cross-resolution 2D→3D supervision projected via native 7.9–9.4 µm `tifxyz` meshes onto the exact same synchrotron beamlines (`9.362 µm @ 113 keV` and `8.640 µm @ 116 keV`) as the 13 Grand Prize evaluation scrolls:

- **`PHerc0139`** (9.362 µm, 38 paired segments, 2 surface prediction zarrs)
- **`PHerc0814`** (9.362 µm, 19 paired segments, 1 surface prediction zarr — recommended cross-scroll validation holdout)
- **`PHerc0500P2`** (9.362 µm, 46 paired segments, 1 surface prediction zarr)
- **`PHerc0841`** (9.366 µm, 3 paired segments, 1 surface prediction zarr)
- **`PHerc0009B`** (8.640 µm, 18 paired segments — matches the 8.64 µm / 116 keV Grand Prize scans!)
- **`PHerc0172`** (7.910 µm, 53 paired segments)
- **`PHercParis4`** (2.400 µm / 7.910 µm, 80 paired segments + April-2026 `ink-detection-3d-zarr`)
- **`PHerc1667`** (7.910 µm, 19 paired segments)

All pseudo-labels in the catalog are restricted to vetted pre-GP recipes (`new_canon_autoresearch_recipe`, `mrg20736-1um`, `timesformer_scroll5`, `ink9um-hybrid3d2d`) and curated Hugging Face `scrollprize/datasets` `ink_9um` annotations to guarantee zero indirect contamination from reserved evaluation regions.

---

## 4. Quick Start (Google Colab A100/H100 or Local)

Open [`notebooks/Colab_3D_Ink_Pipeline.ipynb`](notebooks/Colab_3D_Ink_Pipeline.ipynb) directly in Google Colab, or run from the CLI:

```bash
# Install (pure Python + PyTorch, no C++ compilation needed)
pip install -e ".[train,dev]"

# 1. Verify zero-leakage compliance guard & unit tests
pytest -q
ink3d-audit --ledger manifests/training_regions_used.json

# 2. Stream & project 3D training cubes from S3 Open Data (updates training_regions_used.json)
ink3d-build-dataset \
  --catalog manifests/training_catalog.json \
  --out-dir data/shards \
  --ledger manifests/training_regions_used.json \
  --scrolls PHerc0139 PHerc0814 PHerc0500P2 PHerc0841 PHerc0009B PHerc0172 \
  --crop-size 128 \
  --max-segments-per-scroll 6 \
  --cubes-per-segment 12

# 3. Train multi-task InkSurfaceResUNet3D (BF16 + EMA, cross-scroll holdout on PHerc0814)
ink3d-train \
  --shards-dir data/shards \
  --out-dir checkpoints/resunet3d_v1 \
  --ledger manifests/training_regions_used.json \
  --val-scrolls PHerc0814 \
  --crop-size 128 \
  --epochs 30

# 4. Run whole-volume or z-ROI 3D inference
ink3d-infer \
  --input-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr \
  --checkpoint checkpoints/resunet3d_v1/best.pt \
  --output-zarr outputs/pherc0814_zroi_ink.zarr \
  --pixel-size-um 9.362 \
  --crop-size 128 \
  --overlap 0.25 \
  --z-range 9000 9256
```

---

## 5. Repository Structure

```text
3D-Ink-data/
├── LICENSE
├── pyproject.toml
├── manifests/
│   ├── reserved_regions.json        # Live-verified shapes & top-third cutoffs for all 13 GP scrolls
│   ├── training_catalog.json        # 9 zero-leakage scrolls & 276 vetted tifxyz+ink pairs + DINOVOL list
│   └── training_regions_used.json   # Exact coordinate ledger of every generated/used training cube
├── scripts/
│   └── build_catalog_from_metadata.py
├── src/ink3d/
│   ├── compliance.py                # Fail-closed reserved-region & <= 2.5 mm crop validator (`ink3d-audit`)
│   ├── zarr_io.py                   # OME-Zarr S3/HTTPS/local I/O + crop-local percentile normalization
│   ├── tifxyz_projector.py          # 2D->3D normal-aware ink + recto surface + off-sheet anti-bleed splatting
│   ├── dataset_builder.py           # Cloud-streaming 3D cube shard builder (`ink3d-build-dataset`)
│   ├── losses.py                    # Masked Dice + smoothed BCE + off-sheet anti-bleed + surface loss
│   ├── train.py                     # Reproducible BF16 + EMA training loop (`ink3d-train`)
│   ├── infer.py                     # Low-RAM macro-block whole-volume / z-ROI 3D inference (`ink3d-infer`)
│   └── models/resunet3d.py          # Multi-task 3D Residual Encoder U-Net (`InkSurfaceResUNet3D`)
├── notebooks/
│   └── Colab_3D_Ink_Pipeline.ipynb  # One-click Google Colab A100/H100 notebook
└── tests/
    └── test_pipeline.py             # Compliance, projection, training, and z-ROI inference tests
```

---

## 6. Roadmap Toward the \$150,000 Bar (34-Day Sprint Plan)

1. **Week 1 (Baseline & Data Quality):** Build 500–1,000 `128³` cubes across all 6–8 zero-leakage scrolls; visually verify 2D→3D `tifxyz` registration and train baseline `InkSurfaceResUNet3D` (`base_channels=32/48`).
2. **Week 2 (Human `ink_9um` Integration + `192³`/`256³` Scale-Up):** Add curated human labels from `huggingface.co/buckets/scrollprize/datasets/tree/ink_9um` and scale crops to `192³`–`256³` (≤ 2.40 mm) on A100/H100 with resolution-jitter augmentation bridging 7.91 / 8.64 / 9.362 µm.
3. **Week 3 (Whitelisted DINOVOL 8–9.6 µm Guidance & Self-Distillation):** Enable `dino_distill_dim` supervision from officially whitelisted `scrollprize/dinovol_ps8_9.6um_101626` and `scrollprize/dinovol_8um_ps192_102126`, then run 1–2 rounds of cross-scroll self-distillation strictly on non-reserved scrolls.
4. **Week 4 (Evaluation & Final Submission):** Inspect predictions on held-out regions (`PHerc0814`, `PHerc0009B`, and qualitative inspection on reserved regions per rules without training on them), freeze single unified model + open-source weights + audited `training_regions_used.json`, and submit via the official form before **2027-01-10 23:59 PT**.

---

## License

- Code: **MIT License**
- Derived training data & coordinate manifests built from Vesuvius Challenge Open Data: **CC BY-NC 4.0**
