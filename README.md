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
| `GSE45291` (`RA vs HC` `n=513`, `RA vs SLE` `n=785`) | AUROC `0.9999` / `1.0000`, `91.08%` coverage | **Explicit batch-effect caveat:** harmonize before clinical claims |
| PhysioNet MIT-BIH (`6` records, `12,502` beats) | `+0.356` bpm bias, `0.700` bpm MAE, `0.9973` LORO AUROC | Leave-one-record-out |

## Quick Start
```bash
python3 tests/run_ci_test.py
python3 datasets/download_class_A_datasets_sha256.py --out datasets/class_A_public_archive
python3 models/02_Patient_SNF_GAT_Conformal_Engine.py
```

## Citation & License
MIT License (`LICENSE`). Cite using [`CITATION.cff`](CITATION.cff).
