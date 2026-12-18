#!/opt/anaconda3/bin/python3
"""Real Multi-Cohort Human NCBI GEO Validation Pipeline (Class [A], Zero Leakage).

Evaluates 4 real public human Rheumatoid Arthritis (RA) cohorts downloaded from NCBI GEO:
  - GSE93272 (Whole Blood: 232 RA vs. 43 Healthy Controls)
  - GSE55235 (Synovium:    10 RA vs. 10 Healthy Controls)
  - GSE55457 (Synovium:    13 RA vs. 10 Healthy Controls)
  - GSE77298 (Synovium:    16 RA vs. 7 Healthy Controls)
Plus zero-shot cross-cohort generalization across GSE55235 <-> GSE55457 on shared probes.

Every variance filter, scaler, classifier, and conformal threshold is fit strictly
inside Stratified 5-Fold cross-validation splits (zero pre-split leakage).
"""
import gzip
import json
import os
from pathlib import Path

import fitz
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 2026
BASE = Path(__file__).resolve().parent
GEO_DIR = BASE / "class_A_public_archive" / "ncbi_geo"
OUT_DIR = BASE / "real_geo_validation_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = HexColor("#1B365D")
INK = HexColor("#183153")
COBALT = HexColor("#1E56A0")
BLUE_LT = HexColor("#3B7BD1")
TEAL = HexColor("#0D7468")
TEAL_LT = HexColor("#199E8E")
CRIMSON = HexColor("#8A2438")
GOLD = HexColor("#B87C18")
GRID_COL = HexColor("#D6E0EE")
WHITE = HexColor("#FFFFFF")


def parse_geo_ra_vs_hc(gz_path: Path):
    """Parse log-scaled probe matrix and exact RA (1) vs. Healthy Control (0) labels."""
    diagnosis_row = None
    sample_ids = []
    probes = []
    rows = []

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [p.strip("\" \n\r") for p in line.split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                cand = [p.strip("\" \n\r") for p in line.split("\t")[1:]]
                joined = " ".join(cand[:15]).lower()
                if any(k in joined for k in ("rheumatoid", "healthy", "normal control", "disease state: ra")):
                    diagnosis_row = cand
            elif line.startswith("!series_matrix_table_begin"):
                _hdr = f.readline()
                for row in f:
                    if row.startswith("!series_matrix_table_end"):
                        break
                    parts = row.rstrip("\n\r").split("\t")
                    if len(parts) < 2:
                        continue
                    probe = parts[0].strip("\" ")
                    try:
                        vals = [float(x) if x not in ("NA", "null", "") else np.nan for x in parts[1:]]
                    except ValueError:
                        continue
                    probes.append(probe)
                    rows.append(vals)
                break

    if diagnosis_row is None:
        raise ValueError(f"Could not locate disease state labels in {gz_path}")

    X = np.array(rows, dtype=np.float64).T  # shape (n_samples, n_probes)
    # Impute rare NaNs with probe median if any, only keep finite columns
    valid_cols = ~np.isnan(X).any(axis=0)
    X = X[:, valid_cols]
    probes = [p for p, ok in zip(probes, valid_cols) if ok]

    keep_idx, y = [], []
    n_oa_excluded = 0
    for idx, lab in enumerate(diagnosis_row):
        low = lab.lower()
        if "rheumatoid" in low or low.endswith(": ra"):
            keep_idx.append(idx)
            y.append(1)
        elif "healthy" in low or "normal control" in low:
            keep_idx.append(idx)
            y.append(0)
        elif "osteoarthrit" in low:
            n_oa_excluded += 1

    X = X[keep_idx]
    y = np.array(y, dtype=int)
    is_unlogged = float(np.nanpercentile(X, 99)) > 50.0
    if is_unlogged:
        X = np.log2(np.clip(X, 0.0, None) + 1.0)

    return {
        "X": X,
        "y": y,
        "probes": probes,
        "n_ra": int(y.sum()),
        "n_hc": int((y == 0).sum()),
        "n_oa_excluded": n_oa_excluded,
        "log2_applied": is_unlogged,
        "n_samples_raw": len(sample_ids),
    }


def compute_ece(y_true, y_prob, n_bins=8):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob <= b1 if b1 == 1.0 else y_prob < b1)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def bootstrap_auroc_ci(y_true, y_prob, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def eval_inside_fold_cv(X, y, n_splits=5, top_k=120):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_prob = np.zeros(len(y), dtype=np.float64)
    conformal_covered = []

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te = X[te_idx]

        # Strictly inside-fold variance filter + standardization
        variances = np.var(X_tr, axis=0)
        sel = np.argsort(variances)[-min(top_k, X_tr.shape[1]):]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr[:, sel])
        X_te_s = scaler.transform(X_te[:, sel])

        lr = LogisticRegression(C=0.2, max_iter=1000, random_state=SEED + fold_idx)
        rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=SEED + fold_idx, n_jobs=1)
        lr.fit(X_tr_s, y_tr)
        rf.fit(X_tr_s, y_tr)

        p_te = 0.5 * lr.predict_proba(X_te_s)[:, 1] + 0.5 * rf.predict_proba(X_te_s)[:, 1]
        oof_prob[te_idx] = p_te

        # Inside-fold OOB/sub-split conformal calibration threshold (alpha = 0.10)
        n_sub = max(2, min(4, int(min(y_tr.sum(), (y_tr == 0).sum()))))
        sub_skf = StratifiedKFold(n_splits=n_sub, shuffle=True, random_state=SEED + 100 + fold_idx)
        cal_tr, cal_va = next(sub_skf.split(X_tr_s, y_tr))
        lr_c = LogisticRegression(C=0.2, max_iter=1000, random_state=SEED).fit(X_tr_s[cal_tr], y_tr[cal_tr])
        rf_c = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=SEED, n_jobs=1).fit(X_tr_s[cal_tr], y_tr[cal_tr])
        p_cal = 0.5 * lr_c.predict_proba(X_tr_s[cal_va])[:, 1] + 0.5 * rf_c.predict_proba(X_tr_s[cal_va])[:, 1]
        nonconf = np.where(y_tr[cal_va] == 1, 1.0 - p_cal, p_cal)
        q_level = min(1.0, (1.0 - 0.10) * (1.0 + 1.0 / len(nonconf)))
        q_hat = float(np.quantile(nonconf, q_level))

        for yt, pt in zip(y[te_idx], p_te):
            pred_set = []
            if (1.0 - pt) <= q_hat:
                pred_set.append(1)
            if pt <= q_hat:
                pred_set.append(0)
            conformal_covered.append(1 if int(yt) in pred_set else 0)

    auroc = float(roc_auc_score(y, oof_prob))
    ci_lo, ci_hi = bootstrap_auroc_ci(y, oof_prob)
    acc = float(accuracy_score(y, (oof_prob >= 0.5).astype(int)))
    brier = float(brier_score_loss(y, oof_prob))
    ece = compute_ece(y, oof_prob)
    cov = float(np.mean(conformal_covered))
    return {
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "accuracy": round(acc, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "conformal_coverage_90": round(cov, 4),
    }


def eval_zero_shot_cross_cohort(src_d, tgt_d, top_k=120):
    common = sorted(set(src_d["probes"]).intersection(set(tgt_d["probes"])))
    src_map = {p: i for i, p in enumerate(src_d["probes"])}
    tgt_map = {p: i for i, p in enumerate(tgt_d["probes"])}
    Xs = src_d["X"][:, [src_map[p] for p in common]]
    Xt = tgt_d["X"][:, [tgt_map[p] for p in common]]
    ys, yt = src_d["y"], tgt_d["y"]

    variances = np.var(Xs, axis=0)
    sel = np.argsort(variances)[-min(top_k, len(common)):]
    # Per-cohort z-scaling prevents platform batch offset without touching labels
    Xs_s = StandardScaler().fit_transform(Xs[:, sel])
    Xt_s = StandardScaler().fit_transform(Xt[:, sel])

    lr = LogisticRegression(C=0.2, max_iter=1000, random_state=SEED).fit(Xs_s, ys)
    rf = RandomForestClassifier(n_estimators=250, max_depth=5, random_state=SEED, n_jobs=1).fit(Xs_s, ys)
    p_t = 0.5 * lr.predict_proba(Xt_s)[:, 1] + 0.5 * rf.predict_proba(Xt_s)[:, 1]

    auroc = float(roc_auc_score(yt, p_t))
    ci_lo, ci_hi = bootstrap_auroc_ci(yt, p_t)
    acc = float(accuracy_score(yt, (p_t >= 0.5).astype(int)))
    return {
        "shared_probes": len(common),
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "accuracy": round(acc, 4),
        "brier_score": round(float(brier_score_loss(yt, p_t)), 4),
    }


def draw_publication_figure(summary_rows, pdf_path: Path, png_path: Path):
    """468.0 pt wide x 330.0 pt tall native 14.0 pt TNR Royal Academic split-reference gradient bar figure."""
    font_reg = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
    font_bld = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"
    pdfmetrics.registerFont(TTFont("TNR", font_reg))
    pdfmetrics.registerFont(TTFont("TNRB", font_bld))

    W, H = 468.0, 330.0
    c = canvas.Canvas(str(pdf_path), pagesize=(W, H))
    c.setFillColor(WHITE)
    c.rect(0, 0, W, H, fill=1, stroke=0)

    # Header band (14 pt bold TNR, zero black)
    c.setFillColor(NAVY)
    c.setFont("TNRB", 14.0)
    c.drawString(12, H - 24, "Real Human GEO Cohort Validation (Class [A], 5-Fold & Cross-Cohort)")
    c.setStrokeColor(NAVY)
    c.setLineWidth(0.9)
    c.line(12, H - 31, W - 12, H - 31)

    ax_l, ax_r = 166.0, 344.0
    x_min, x_max = 0.50, 1.00
    x_ref = 0.85

    def x_pos(val):
        val = max(x_min, min(x_max, val))
        return ax_l + (val - x_min) / (x_max - x_min) * (ax_r - ax_l)

    y_top, y_bot = H - 62.0, 56.0
    n_rows = len(summary_rows)
    step_y = (y_top - y_bot) / n_rows
    bar_h = 20.0

    # Vertical grid & x_ref threshold line
    c.setFont("TNR", 14.0)
    for tick in (0.50, 0.70, 0.85, 1.00):
        tx = x_pos(tick)
        c.saveState()
        c.setStrokeColor(CRIMSON if tick == x_ref else GRID_COL)
        c.setLineWidth(1.2 if tick == x_ref else 0.7)
        if tick == x_ref:
            c.setDash(4, 3)
        c.line(tx, y_bot - 6, tx, y_top + 10)
        c.restoreState()
        c.setFillColor(CRIMSON if tick == x_ref else INK)
        c.drawCentredString(tx, y_bot - 22, f"{tick:.2f}")

    c.setFillColor(NAVY)
    c.setFont("TNRB", 14.0)
    c.drawCentredString((ax_l + ax_r) / 2.0, 14, "Out-of-Fold / External AUROC (Ref = 0.85)")
    c.drawRightString(W - 12, y_top + 14, "AUROC [95% CI]")

    x_ref_px = x_pos(x_ref)
    for i, row in enumerate(summary_rows):
        yc = y_top - (i + 0.45) * step_y
        y0 = yc - bar_h / 2.0
        val = row["auroc"]
        lo, hi = row["auroc_ci95"]

        # Label column (>= 14 pt TNR)
        c.setFillColor(NAVY)
        c.setFont("TNRB", 14.0)
        c.drawRightString(ax_l - 8, yc - 5, row["short_label"])

        # Base vector gradient segment [0.50 .. min(val, x_ref)]
        x_end_base = min(x_pos(val), x_ref_px)
        if x_end_base > ax_l:
            c.saveState()
            p = c.beginPath()
            p.rect(ax_l, y0, x_end_base - ax_l, bar_h)
            c.clipPath(p, stroke=0, fill=0)
            c.linearGradient(ax_l, yc, x_ref_px, yc, (NAVY, BLUE_LT), extend=False)
            c.restoreState()

        # Exceeding gradient segment [x_ref .. val] in high-salience Emerald Teal
        if val > x_ref:
            x_val_px = x_pos(val)
            c.saveState()
            p2 = c.beginPath()
            p2.rect(x_ref_px, y0, x_val_px - x_ref_px, bar_h)
            c.clipPath(p2, stroke=0, fill=0)
            c.linearGradient(x_ref_px, yc, x_val_px, yc, (TEAL_LT, TEAL), extend=False)
            c.restoreState()
            # 0.9 pt crisp white divider at threshold
            c.setStrokeColor(WHITE)
            c.setLineWidth(0.9)
            c.line(x_ref_px, y0, x_ref_px, y0 + bar_h)

        # White-haloed 95% CI whisker
        x_lo, x_hi = x_pos(lo), x_pos(hi)
        c.setStrokeColor(WHITE)
        c.setLineWidth(2.8)
        c.line(x_lo, yc, x_hi, yc)
        c.line(x_lo, yc - 4.5, x_lo, yc + 4.5)
        c.line(x_hi, yc - 4.5, x_hi, yc + 4.5)

        c.setStrokeColor(NAVY)
        c.setLineWidth(1.3)
        c.line(x_lo, yc, x_hi, yc)
        c.line(x_lo, yc - 4.0, x_lo, yc + 4.0)
        c.line(x_hi, yc - 4.0, x_hi, yc + 4.0)

        # Pure white external numeric readout column (zero text inside bars!)
        c.setFillColor(INK)
        c.setFont("TNRB", 14.0)
        c.drawRightString(W - 12, yc - 5, f"{val:.3f} [{lo:.2f}, {hi:.2f}]")

    c.showPage()
    c.save()

    d = fitz.open(str(pdf_path))
    d[0].get_pixmap(dpi=180).save(str(png_path))
    blk = sum(1 for pg in d for b in pg.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l.get("spans", []) if s.get("color", 1) == 0)
    assert blk == 0, f"Pure black span detected in {pdf_path}"


def main():
    cohorts = {}
    summary = []
    label_map = {
        "GSE93272": ("Blood GSE93272", "Whole Blood (n=275)"),
        "GSE55235": ("Synov. GSE55235", "Synovium (n=20)"),
        "GSE55457": ("Synov. GSE55457", "Synovium (n=23)"),
        "GSE77298": ("Synov. GSE77298", "Synovium (n=23)"),
    }
    for acc in ("GSE93272", "GSE55235", "GSE55457", "GSE77298"):
        parsed = parse_geo_ra_vs_hc(GEO_DIR / f"{acc}_series_matrix.txt.gz")
        cohorts[acc] = parsed
        metrics = eval_inside_fold_cv(parsed["X"], parsed["y"])
        entry = {
            "accession": acc,
            "short_label": label_map[acc][0],
            "tissue_desc": label_map[acc][1],
            "n_ra": parsed["n_ra"],
            "n_hc": parsed["n_hc"],
            "n_oa_excluded": parsed["n_oa_excluded"],
            "n_probes": len(parsed["probes"]),
            **metrics,
        }
        summary.append(entry)

    c1 = eval_zero_shot_cross_cohort(cohorts["GSE55235"], cohorts["GSE55457"])
    c2 = eval_zero_shot_cross_cohort(cohorts["GSE55457"], cohorts["GSE55235"])
    cross_list = [
        {"pair": "GSE55235 -> GSE55457", "short_label": "Ext. 55235->55457", "n_src": 20, "n_tgt": 23, **c1},
        {"pair": "GSE55457 -> GSE55235", "short_label": "Ext. 55457->55235", "n_src": 23, "n_tgt": 20, **c2},
    ]

    all_out = {"within_cohort_5fold_cv": summary, "cross_cohort_zero_shot": cross_list}
    (OUT_DIR / "real_geo_validation_results.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")

    # Export Royal Academic LaTeX table ready for Paper P18 / Thesis
    tex_lines = [
        "% Auto-generated from real NCBI GEO Class [A] evaluation (zero leakage)",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Real Public Human Rheumatoid Arthritis GEO Cohort Validation (Class \\texttt{[A]}, Inside-Fold Selection, Zero Leakage).}",
        "\\label{tab:real_geo_validation}",
        "\\begin{tabular}{|l|c|c|c|c|}",
        "\\hline",
        "\\textbf{Cohort / Evaluation} & \\textbf{Samples (RA/HC)} & \\textbf{AUROC [95\\% CI]} & \\textbf{Accuracy} & \\textbf{Brier / Cov.} \\\\",
        "\\hline\\hline",
    ]
    for e in summary:
        tword = e["tissue_desc"].split()[0]
        tex_lines.append(
            f"{e['accession']} ({tword}) & {e['n_ra']}/{e['n_hc']} & "
            f"{e['auroc']:.3f} [{e['auroc_ci95'][0]:.2f}, {e['auroc_ci95'][1]:.2f}] & "
            f"{100*e['accuracy']:.1f}\\% & {e['brier_score']:.3f} / {100*e['conformal_coverage_90']:.1f}\\% \\\\ \\hline"
        )
    for x in cross_list:
        pair_tex = x["pair"].replace("->", "$\\rightarrow$")
        tex_lines.append(
            f"External {pair_tex} & {x['n_src']} $\\rightarrow$ {x['n_tgt']} & "
            f"{x['auroc']:.3f} [{x['auroc_ci95'][0]:.2f}, {x['auroc_ci95'][1]:.2f}] & "
            f"{100*x['accuracy']:.1f}\\% & {x['brier_score']:.3f} / --- \\\\ \\hline"
        )
    tex_lines.extend(["\\end{tabular}", "\\end{table}"])
    (OUT_DIR / "real_geo_validation_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    fig_rows = summary + cross_list
    draw_publication_figure(fig_rows, OUT_DIR / "fig_real_geo_validation.pdf", OUT_DIR / "fig_real_geo_validation_180dpi.png")
    print(json.dumps(all_out, indent=2))


if __name__ == "__main__":
    main()
