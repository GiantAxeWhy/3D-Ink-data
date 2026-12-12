# Vesuvius Challenge · 3D Ink Detection Prize — Submission Checklist

**Deadline:** 2027-01-10 23:59 PT (2027-01-11 15:59 Beijing Time)  
**Target Bar:** ≥ 10 consecutive legible Greek letters in ≥ 5 reserved scroll top-thirds (pure 3D volumetric inference, `<= 2.5 mm` crop, zero segmentation/mesh dependence)

## Deliverables Status

| # | Requirement | Status | Artifact / Command |
| :--- | :--- | :--- | :--- |
| 1 | **Open-source training & inference repository** | Ready | `https://github.com/GiantAxeWhy/3D-Ink-data` |
| 2 | **Audited zero-leakage training coordinate ledgers** | **Done** (`0` violations) | `manifests/training_regions_v6_c192.json` (`1,773`), `v5_c192.json` (`1,777`), `v4_c192.json` (`916`), `v3_zerodrift.json` (`1,232`) |
| 3 | **Whole-volume & z-ROI inference CLI (`<= 2.5 mm`, zero mesh/seg)** | **Done** (`10/10 pytest`) | `ink3d-infer` (`src/ink3d/infer.py`, supports `--checkpoint` multi-backbone ensemble, `--ensemble-weights`, `--z-range`, `--overlap`, `--tta-mode 4/8`, `--surface-gate-alpha`) |
| 4 | **Method write-up & run instructions** | **Done** | `docs/METHOD.md`, `README.md` |
| 5 | **Round 5 (`640k v3`) + Round 6 (`305k v2` 4-skip) Heterogeneous Ensemble** | **Done** (**Macro AUC `0.7750`**, `PHerc0814 0.7418`, `PHerc0009B 0.8081` / Tri `0.8157`) | `round5_c192_best.pt` (`802.5 MB`) + `round6b_305k_c192_best.pt` (`388.0 MB`) + `round4b_c192_best.pt` (`936.1 MB`) on Drive |
| 6 | **Qualitative inference-only preview on GP reserved top-thirds + 15 mm strip** | **Done** (`PHerc0125/0211/0800`) | `docs/assets/round6_hetero_gp_preview_*.png`, `docs/assets/wide15mm_hetero_*.png`, `docs/results/round6_hetero_gp_preview_summary.json` |
| 7 | **Publicly hosted final model weights (`best.pt`)** | **Next (5 min)** | Upload `round5_c192_best.pt` + `round6b_305k_c192_best.pt` (+ `round4b_c192_best.pt`) via Hugging Face Hub (Cell 4 of `Colab_Round6_305k_Ensemble_192.ipynb`) + add download URL to `README.md` |
| 8 | **Final `pytest` + `ink3d-audit` + official submission form** | **Ready after #7** | Submit at `https://scrollprize.org/prizes` before 2027-01-10 23:59 PT |
