# Patient-GAT Autoimmune & Conformal Prediction Benchmarks (`Class [A]`)

[![License: MIT](https://img.shields.io/badge/License-MIT-1B365D.svg)](LICENSE)
[![CI](https://github.com/Arpan-Nishu/patient-gat-autoimmune-conformal/actions/workflows/ci.yml/badge.svg)](https://github.com/Arpan-Nishu/patient-gat-autoimmune-conformal/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arpan-Nishu/patient-gat-autoimmune-conformal/blob/main/notebooks/01_Real_Human_GEO_and_MITBIH_PatientGAT_Colab.ipynb)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo%20DOI-pending%20v1.0.0-475569.svg)](.zenodo.json)

End-to-end download, SHA-256 verification, leakage-free validation, inductive PyTorch `Patient-GAT` modeling, and Split-Conformal calibration (`alpha = 0.10`) across **public de-identified human datasets (`Class [A]`)**:
- **Five NCBI GEO Rheumatoid Arthritis (RA) cohorts (`1,146` human samples):** `GSE93272`, `GSE55235`, `GSE55457`, `GSE77298`, and `GSE45291`.
- **Six PhysioNet MIT-BIH Arrhythmia Database records (`12,502` annotated heartbeats):** `100, 101, 106, 108, 119, 200`.

## Verified Benchmarks (`Class [A]`)

| Benchmark | Verified Metric | Note |
|---|---|---|
| `GSE93272` (whole-blood RA vs HC) | `Patient-GAT` AUROC `0.9453`, `90.91%` coverage | Held-out Split-Conformal |
| `GSE55235 / GSE55457 / GSE77298` (synovial) | `Patient-GAT` AUROC `0.9375–1.0000` | Multi-center synovial tissue |
| `GSE45291` (`RA vs HC` `n=513`, `RA vs SLE` `n=785`) | Within-cohort AUROC `0.9999` / `1.0000`, `91.08%` coverage | **Explicit batch-effect caveat:** see cross-platform LOCO below |
| **Multi-Center Synovial LOCO** (`22,277` shared probes, `n=66`) | **Rank-quantile mean AUROC `0.9723`** vs `0.9459` raw (`GSE55235` `1.0000`, `GSE55457` `0.9615`, `GSE77298` `0.9554`) | Zero-leakage per-patient rank scaling (`06_Cross_Cohort_Rank_Harmonized_LOCO_Validation.py`) |
| **Whole-Blood `GPL570 ↔ GPL13158`** (`54,613` probes, `n=788`) | Raw mean AUROC `0.4684` vs rank `0.5327` (`GSE93272→GSE45291`: `0.2063` raw / `0.5880` rank) | **Honest finding:** direct cross-platform blood transfer requires explicit domain adaptation |
| **Unified 5-Cohort LOCO** (`22,215` probes, `n=854`) | Raw mean AUROC **`0.8930`** vs global rank `0.6054` | Tissue-specific harmonization outperforms global rank-scaling across blood + synovium |
| PhysioNet MIT-BIH (`6` records, `12,502` beats) | `+0.356` bpm bias, `0.700` bpm MAE, `0.9973` LORO AUROC | Leave-one-record-out |

## Quick Start
```bash
python3 tests/run_ci_test.py
python3 datasets/download_class_A_datasets_sha256.py --out datasets/class_A_public_archive
python3 models/02_Patient_SNF_GAT_Conformal_Engine.py
python3 models/06_Cross_Cohort_Rank_Harmonized_LOCO_Validation.py
```

## Citation & License
MIT License (`LICENSE`). Cite using [`CITATION.cff`](CITATION.cff).
