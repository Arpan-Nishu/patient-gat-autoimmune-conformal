#!/usr/bin/env python3
"""Zero-Leakage Cross-Platform & Leave-One-Cohort-Out (LOCO) Rank-Harmonization Benchmark.

Evaluates five real de-identified public human NCBI GEO Rheumatoid Arthritis (RA) cohorts
(Class [A], GSE93272, GSE55235, GSE55457, GSE77298, GSE45291):
  - Normalizes Affymetrix GPL13158 (_PM_) probe IDs onto GPL570 -> 54,613 shared probes
    between Whole-Blood GSE93272 and GSE45291; 22,277 shared probes across the 3 synovial
    cohorts; 22,215 shared probes across all 5 cohorts.
  - Compares RAW StandardScaler (fitted on training cohorts ONLY) against ZERO-LEAKAGE
    Within-Sample Rank-Quantile Harmonization (per-patient rankdata scaled to [0, 1],
    zero cross-sample pooling).
  - Performs training-only top-K Welch t-statistic feature selection (K=200), L2 Logistic
    Regression, and held-out Split-Conformal calibration (alpha=0.10, split inside the
    training cohorts only).

Usage:
  OMNIRA_GEO_DIR=/path/to/ncbi_geo python3 06_Cross_Cohort_Rank_Harmonized_LOCO_Validation.py
"""
import collections
import gzip
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

SEED = 2026
np.random.seed(SEED)

BASE = Path(__file__).resolve().parent
DEFAULT_GEO_DIRS = [
    BASE.parent / "04_Public_Datasets_and_GitHub_Zenodo_Kit" / "class_A_public_archive" / "ncbi_geo",
    BASE.parent / "datasets" / "class_A_public_archive" / "ncbi_geo",
    BASE.parent / "datasets_and_benchmarks" / "class_A_public_archive" / "ncbi_geo",
]
OUT_DIR = BASE / "outputs"


def resolve_geo_dir() -> Path:
    env_dir = os.environ.get("OMNIRA_GEO_DIR")
    if env_dir:
        return Path(env_dir)
    for cand in DEFAULT_GEO_DIRS:
        if cand.exists():
            return cand
    return DEFAULT_GEO_DIRS[0]


def parse_geo_cohort(gz_path: Path, norm_pm: bool = False):
    diag_row = None
    probe_ids = []
    rows = []

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_characteristics_ch1"):
                cand = [p.strip('" \n\r') for p in line.split("\t")[1:]]
                joined = " ".join(cand[:40]).lower()
                if any(k in joined for k in ("rheumatoid", "healthy", "normal control", "disease state: ra", "disease:")):
                    if diag_row is None or len(set(cand)) > 1:
                        all_low = " ".join(set(cand)).lower()
                        if any(k in all_low for k in ("rheumatoid", "healthy", "normal control", ": ra")):
                            diag_row = cand
            elif line.startswith("!series_matrix_table_begin"):
                _ = f.readline()
                for row in f:
                    if row.startswith("!series_matrix_table_end"):
                        break
                    parts = row.rstrip("\n\r").split("\t")
                    if len(parts) < 2:
                        continue
                    pid = parts[0].strip().strip('"')
                    if norm_pm:
                        pid = pid.replace("_PM_", "_")
                    try:
                        vals = [float(x) if x not in ("NA", "null", "") else np.nan for x in parts[1:]]
                    except ValueError:
                        continue
                    probe_ids.append(pid)
                    rows.append(vals)
                break

    if diag_row is None:
        raise ValueError(f"Could not locate RA/HC label row in {gz_path.name}")

    keep, y = [], []
    for i, lab in enumerate(diag_row):
        low = lab.lower()
        if "lupus" in low or "sle" in low or "osteoarthritis" in low or low.endswith(": oa"):
            continue
        if "rheumatoid" in low or low.endswith(": ra") or " ra " in f" {low} " or low.startswith("ra"):
            keep.append(i)
            y.append(1)
        elif "healthy" in low or "normal control" in low or "control" in low:
            keep.append(i)
            y.append(0)

    X = np.array(rows, dtype=np.float32).T  # (samples, probes)
    X = X[keep]
    y = np.array(y, dtype=int)

    valid = ~np.isnan(X).any(axis=0)
    X = X[:, valid]
    probe_ids = [p for p, ok in zip(probe_ids, valid) if ok]

    if float(np.percentile(X[: min(50, len(X))], 99)) > 50.0:
        X = np.log2(np.clip(X, 0.0, None) + 1.0)

    # Deduplicate probe IDs keeping first occurrence
    seen = {}
    uniq_idx = []
    for idx, pid in enumerate(probe_ids):
        if pid not in seen:
            seen[pid] = True
            uniq_idx.append(idx)
    X = X[:, uniq_idx]
    probe_ids = [probe_ids[i] for i in uniq_idx]
    return probe_ids, X, y


def align_cohorts(cohorts: dict[str, tuple[list[str], np.ndarray, np.ndarray]], names: list[str]):
    common = set(cohorts[names[0]][0])
    for n in names[1:]:
        common &= set(cohorts[n][0])
    common_sorted = sorted(common)
    aligned = {}
    for n in names:
        pids, X, y = cohorts[n]
        idx_map = {p: i for i, p in enumerate(pids)}
        cols = [idx_map[p] for p in common_sorted]
        aligned[n] = (X[:, cols], y)
    return common_sorted, aligned


def within_sample_rank_quantile(X: np.ndarray) -> np.ndarray:
    """Strictly per-patient rank normalization to [0, 1] (zero cross-sample leakage)."""
    out = np.empty_like(X, dtype=np.float32)
    denom = max(X.shape[1] - 1, 1)
    for i in range(X.shape[0]):
        out[i] = (rankdata(X[i], method="average") - 1.0) / denom
    return out


def top_k_welch_idx(X: np.ndarray, y: np.ndarray, k: int = 200) -> np.ndarray:
    x1 = X[y == 1]
    x0 = X[y == 0]
    m1, m0 = x1.mean(axis=0), x0.mean(axis=0)
    v1, v0 = x1.var(axis=0, ddof=1), x0.var(axis=0, ddof=1)
    t_abs = np.abs(m1 - m0) / np.sqrt(v1 / max(len(x1), 1) + v0 / max(len(x0), 1) + 1e-8)
    k_eff = min(k, X.shape[1])
    return np.argpartition(t_abs, -k_eff)[-k_eff:]


def fit_eval_transfer(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, mode: str, top_k: int = 200, alpha: float = 0.10) -> dict:
    if mode == "rank_quantile":
        X_tr_p = within_sample_rank_quantile(X_tr)
        X_te_p = within_sample_rank_quantile(X_te)
    elif mode == "raw_zscore":
        X_tr_p = X_tr.copy()
        X_te_p = X_te.copy()
    else:
        raise ValueError(mode)

    # Split calibration set inside training cohorts only (20% stratified)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fit_idx, cal_idx = next(sss.split(X_tr_p, y_tr))

    sel = top_k_welch_idx(X_tr_p[fit_idx], y_tr[fit_idx], k=top_k)
    scaler = StandardScaler()
    X_fit_s = scaler.fit_transform(X_tr_p[fit_idx][:, sel])
    X_cal_s = scaler.transform(X_tr_p[cal_idx][:, sel])
    X_te_s = scaler.transform(X_te_p[:, sel])

    clf = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=SEED)
    clf.fit(X_fit_s, y_tr[fit_idx])

    p_cal = clf.predict_proba(X_cal_s)[:, 1]
    scores_cal = np.where(y_tr[cal_idx] == 1, 1.0 - p_cal, p_cal)
    n_cal = len(scores_cal)
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    qhat = float(np.quantile(scores_cal, q_level))

    p_te = clf.predict_proba(X_te_s)[:, 1]
    pred_te = (p_te >= 0.5).astype(int)
    in_set = np.where(y_te == 1, (1.0 - p_te) <= qhat, p_te <= qhat)
    singleton = ((p_te <= qhat) ^ ((1.0 - p_te) <= qhat))

    return {
        "mode": mode,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "test_ra": int(y_te.sum()),
        "test_hc": int((y_te == 0).sum()),
        "auroc": round(float(roc_auc_score(y_te, p_te)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y_te, pred_te)), 4),
        "brier": round(float(brier_score_loss(y_te, p_te)), 4),
        "conformal_cov_alpha10": round(float(in_set.mean()), 4),
        "conformal_singleton_rate": round(float(singleton.mean()), 4),
        "qhat": round(qhat, 4),
    }


def main():
    geo_dir = resolve_geo_dir()
    if not geo_dir.exists():
        raise FileNotFoundError(f"GEO archive not found at {geo_dir}. Set OMNIRA_GEO_DIR.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("GSE93272", "Whole Blood (GPL570)", False),
        ("GSE45291", "Whole Blood (GPL13158)", True),
        ("GSE55235", "Synovial Tissue (GPL96)", False),
        ("GSE55457", "Synovial Tissue (GPL96)", False),
        ("GSE77298", "Synovial Tissue (GPL570)", False),
    ]
    cohorts = {}
    cohort_summary = {}
    for acc, desc, norm_pm in specs:
        pids, X, y = parse_geo_cohort(geo_dir / f"{acc}_series_matrix.txt.gz", norm_pm=norm_pm)
        cohorts[acc] = (pids, X, y)
        cohort_summary[acc] = {
            "description": desc,
            "n_samples_ra_vs_hc": int(len(y)),
            "ra": int(y.sum()),
            "hc": int((y == 0).sum()),
            "valid_probes": int(len(pids)),
        }
        print(f"[PARSED] {acc} ({desc}): n={len(y)} (RA={int(y.sum())}, HC={int((y==0).sum())}), probes={len(pids):,}")

    # Task A: Cross-platform whole-blood transfer (GPL570 <-> GPL13158)
    wb_probes, wb = align_cohorts(cohorts, ["GSE93272", "GSE45291"])
    print(f"\n=== Task A: Whole-Blood Cross-Platform Transfer ({len(wb_probes):,} shared probes) ===")
    task_a = []
    for tr, te in (("GSE93272", "GSE45291"), ("GSE45291", "GSE93272")):
        for mode in ("raw_zscore", "rank_quantile"):
            res = fit_eval_transfer(wb[tr][0], wb[tr][1], wb[te][0], wb[te][1], mode)
            res.update({"train": tr, "test": te, "shared_probes": len(wb_probes)})
            task_a.append(res)
            print(f"  {tr} -> {te} [{mode:13s}] | AUROC={res['auroc']:.4f} | BalAcc={res['bal_acc']:.4f} | Brier={res['brier']:.4f} | Cov={res['conformal_cov_alpha10']:.4f}")

    # Task B: Synovial multi-center LOCO (GPL96 <-> GPL96 <-> GPL570)
    syn_names = ["GSE55235", "GSE55457", "GSE77298"]
    syn_probes, syn = align_cohorts(cohorts, syn_names)
    print(f"\n=== Task B: Synovial Multi-Center LOCO ({len(syn_probes):,} shared probes) ===")
    task_b = []
    for hold in syn_names:
        others = [n for n in syn_names if n != hold]
        X_tr = np.vstack([syn[n][0] for n in others])
        y_tr = np.concatenate([syn[n][1] for n in others])
        for mode in ("raw_zscore", "rank_quantile"):
            res = fit_eval_transfer(X_tr, y_tr, syn[hold][0], syn[hold][1], mode)
            res.update({"train": "+".join(others), "test": hold, "shared_probes": len(syn_probes)})
            task_b.append(res)
            print(f"  hold={hold} [{mode:13s}] | AUROC={res['auroc']:.4f} | BalAcc={res['bal_acc']:.4f} | Brier={res['brier']:.4f} | Cov={res['conformal_cov_alpha10']:.4f}")

    # Task C: Unified 5-cohort LOCO (including honest cross-tissue blood <-> synovium shift)
    all_names = ["GSE93272", "GSE45291", "GSE55235", "GSE55457", "GSE77298"]
    all_probes, all_al = align_cohorts(cohorts, all_names)
    print(f"\n=== Task C: All-5-Cohort Unified LOCO ({len(all_probes):,} shared probes) ===")
    task_c = []
    for hold in all_names:
        others = [n for n in all_names if n != hold]
        X_tr = np.vstack([all_al[n][0] for n in others])
        y_tr = np.concatenate([all_al[n][1] for n in others])
        for mode in ("raw_zscore", "rank_quantile"):
            res = fit_eval_transfer(X_tr, y_tr, all_al[hold][0], all_al[hold][1], mode)
            res.update({"train": "+".join(others), "test": hold, "shared_probes": len(all_probes)})
            task_c.append(res)
            print(f"  hold={hold} [{mode:13s}] | AUROC={res['auroc']:.4f} | BalAcc={res['bal_acc']:.4f} | Brier={res['brier']:.4f} | Cov={res['conformal_cov_alpha10']:.4f}")

    def mean_auroc(rows, mode):
        vals = [r["auroc"] for r in rows if r["mode"] == mode]
        return round(float(np.mean(vals)), 4)

    out = {
        "evidence_class": "A (Real Public Human NCBI GEO Archives)",
        "seed": SEED,
        "cohorts": cohort_summary,
        "shared_probes": {
            "whole_blood_gse93272_gse45291": len(wb_probes),
            "synovial_3cohorts": len(syn_probes),
            "all_5_cohorts": len(all_probes),
        },
        "summary_mean_auroc": {
            "task_a_whole_blood_raw": mean_auroc(task_a, "raw_zscore"),
            "task_a_whole_blood_rank": mean_auroc(task_a, "rank_quantile"),
            "task_b_synovial_loco_raw": mean_auroc(task_b, "raw_zscore"),
            "task_b_synovial_loco_rank": mean_auroc(task_b, "rank_quantile"),
            "task_c_all5_loco_raw": mean_auroc(task_c, "raw_zscore"),
            "task_c_all5_loco_rank": mean_auroc(task_c, "rank_quantile"),
        },
        "task_a_whole_blood_cross_platform": task_a,
        "task_b_synovial_multicenter_loco": task_b,
        "task_c_unified_5cohort_loco": task_c,
    }
    out_p = OUT_DIR / "cross_cohort_rank_harmonized_loco_results.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {out_p}")
    print("SUMMARY MEAN AUROC:", json.dumps(out["summary_mean_auroc"], indent=2))


if __name__ == "__main__":
    main()
