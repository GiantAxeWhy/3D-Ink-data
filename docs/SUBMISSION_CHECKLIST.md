# Vesuvius Challenge · 3D Ink Detection Prize — Submission Checklist

**Deadline:** 2027-01-10 23:59 PT (2027-01-11 15:59 Beijing Time)  
**Target Bar:** ≥ 10 consecutive legible Greek letters in ≥ 5 reserved scroll top-thirds (pure 3D volumetric inference, `<= 2.5 mm` crop, zero segmentation/mesh dependence)

## Deliverables Status

| # | Requirement | Status | Artifact / Command |
| :--- | :--- | :--- | :--- |
| 1 | **Open-source training & inference repository** | Ready | `https://github.com/GiantAxeWhy/3D-Ink-data` |
| 2 | **Audited zero-leakage training coordinate ledger** | Ready (Round 3) / In Progress (Round 4 `192³`) | `manifests/training_regions_v3_zerodrift.json` (`0` violations), `ink3d-audit` |
| 3 | **Whole-volume & z-ROI inference CLI (`<= 2.5 mm`, zero mesh/seg)** | Ready | `ink3d-infer` (`src/ink3d/infer.py`, supports `--z-range`, `--overlap`, `--tta-mode 4/8`, `--surface-gate-alpha`) |
| 4 | **Method write-up & run instructions** | Ready (awaiting Round 4 numbers) | `docs/METHOD.md`, `README.md` |
| 5 | **Round 4 native `192³` BF16 training + 5 mm flattened eval** | **Running on Colab Pro+ L4 (24 GB)** | `MyDrive/vesuvius_3d_ink/round4_c192` (auto-synced every 3 min) |
| 6 | **Qualitative inference-only preview on GP reserved top-thirds** | Tool Ready (`scripts/preview_gp_reserved_roi.py`) | Run via `notebooks/Colab_GP_Preview_and_Publish.ipynb` once Round 4 finishes |
| 7 | **Publicly hosted final model weights (`best.pt`)** | Pending Round 4 completion | Upload via Hugging Face Hub / GitHub Release + link in `README.md` & `docs/METHOD.md` |
| 8 | **Final `pytest` + `ink3d-audit` + clean submission form** | Pending #5–#7 | Submit at `https://scrollprize.org/prizes` before deadline |
