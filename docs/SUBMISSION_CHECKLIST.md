# Vesuvius Challenge · 3D Ink Detection Prize — Submission Checklist

**Deadline:** 2027-01-10 23:59 PT (2027-01-11 15:59 Beijing Time)  
**Target Bar:** ≥ 10 consecutive legible Greek letters in ≥ 5 reserved scroll top-thirds (pure 3D volumetric inference, `<= 2.5 mm` crop, zero segmentation/mesh dependence)

## Deliverables Status

| # | Requirement | Status | Artifact / Command |
| :--- | :--- | :--- | :--- |
| 1 | **Open-source training & inference repository** | Ready | `https://github.com/GiantAxeWhy/3D-Ink-data` |
| 2 | **Audited zero-leakage training coordinate ledger** | **Done** (`0` violations) | `manifests/training_regions_v4_c192.json` (`916` `192³` cubes) & `manifests/training_regions_v3_zerodrift.json` (`1,232` `128³` cubes) |
| 3 | **Whole-volume & z-ROI inference CLI (`<= 2.5 mm`, zero mesh/seg)** | **Done** (`8/8 pytest`) | `ink3d-infer` (`src/ink3d/infer.py`, supports `--z-range`, `--overlap`, `--tta-mode 4/8`, `--surface-gate-alpha`) |
| 4 | **Method write-up & run instructions** | **Done** | `docs/METHOD.md`, `README.md` |
| 5 | **Round 4 native `192³` BF16 training + 5 mm flattened eval** | **Done** (`AUC 0.8116` / `0.6893`) | `round4b_c192_best.pt` (`MyDrive/vesuvius_3d_ink/round4_c192/checkpoints/dinovol640k_r4_c192_phase4b/best.pt`) |
| 6 | **Qualitative inference-only preview on GP reserved top-thirds** | **Done** (`PHerc0125/0211/0800`) | `docs/assets/gp_preview_round4b_c192_*.png`, `docs/results/gp_preview_round4b_c192_summary.json` |
| 7 | **Publicly hosted final model weights (`best.pt`)** | **Next (5 min)** | Upload `round4b_c192_best.pt` via Hugging Face Hub (Cell 4 of `Colab_GP_Preview_and_Publish.ipynb`) or GitHub Release + add download URL to `README.md` |
| 8 | **Final `pytest` + `ink3d-audit` + official submission form** | **Ready after #7** | Submit at `https://scrollprize.org/prizes` before 2027-01-10 23:59 PT |
