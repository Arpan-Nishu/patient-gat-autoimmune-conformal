#!/opt/anaconda3/bin/python3
"""Real Large Human NCBI GEO Cohort GSE45291 — Differential Autoimmune Validation (Class [A]).

Evaluates native PyTorch Inductive Multi-Head Patient-GAT + Held-Out Split-Conformal (alpha=0.10)
strictly inside 5-fold Stratified CV (zero pre-split leakage) across TWO real human tasks:
  - Task 1: RA vs. Healthy Control (disease detection in large whole-blood cohort)
  - Task 2: RA vs. SLE (differential autoimmune specificity vs. Systemic Lupus Erythematosus)

Outputs:
  - outputs/gse45291_differential_gat_results.json
  - outputs/table_gse45291_differential.tex
  - outputs/fig_gse45291_ra_vs_sle_gat.pdf (468.0 pt, 14.0 pt TNR, Royal Academic zero #000000)
"""
import collections
import gzip
import json
from pathlib import Path

import fitz
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 2026
np.random.seed(SEED)
torch.manual_seed(SEED)

import os
BASE = Path(__file__).resolve().parent
GEO_FILE = Path(os.environ.get("OMNIRA_GEO_DIR", str(BASE.parent / "datasets" / "class_A_public_archive" / "ncbi_geo"))) / "GSE45291_series_matrix.txt.gz"
OUT_DIR = BASE / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = HexColor("#1B365D")
INK = HexColor("#183153")
BLUE_LT = HexColor("#3B7BD1")
TEAL = HexColor("#0D7468")
TEAL_LT = HexColor("#199E8E")
CRIMSON = HexColor("#8A2438")
GRID_COL = HexColor("#D6E0EE")
WHITE = HexColor("#FFFFFF")


def parse_gse45291():
    diag_row = None
    char_rows = []
    title_row = None
    rows = []

    with gzip.open(GEO_FILE, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                title_row = [p.strip("\" \n\r") for p in line.split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                cand = [p.strip("\" \n\r") for p in line.split("\t")[1:]]
                char_rows.append(cand)
                low = " ".join(cand[:40]).lower()
                if any(k in low for k in ("rheumatoid", "lupus", "sle", "healthy", "control", "disease")):
                    # Pick the row with richest disease labels
                    if diag_row is None or len(set(cand)) > 1:
                        if any(k in " ".join(set(cand)).lower() for k in ("ra", "sle", "control", "healthy", "lupus", "rheumatoid")):
                            diag_row = cand
            elif line.startswith("!series_matrix_table_begin"):
                _ = f.readline()
                for row in f:
                    if row.startswith("!series_matrix_table_end"):
                        break
                    parts = row.rstrip("\n\r").split("\t")
                    if len(parts) < 2:
                        continue
                    try:
                        vals = [float(x) if x not in ("NA", "null", "") else np.nan for x in parts[1:]]
                    except ValueError:
                        continue
                    rows.append(vals)
                break

    src_labels = diag_row if diag_row is not None else title_row
    counts = dict(collections.Counter(src_labels))
    print("PARSED_DIAG_COUNTS:", counts)

    X = np.array(rows, dtype=np.float32).T
    valid_cols = ~np.isnan(X).any(axis=0)
    X = X[:, valid_cols]
    if float(np.percentile(X[:min(50, len(X))], 99)) > 50.0:
        X = np.log2(np.clip(X, 0.0, None) + 1.0)

    classes = []
    for lab in src_labels:
        low = lab.lower()
        if "rheumatoid" in low or low.endswith(": ra") or " ra " in f" {low} " or low.startswith("ra"):
            classes.append("RA")
        elif "lupus" in low or "sle" in low:
            classes.append("SLE")
        elif "control" in low or "healthy" in low or "normal" in low:
            classes.append("HC")
        else:
            classes.append("OTHER")
    classes = np.array(classes)
    print("MAPPED_COUNTS:", dict(collections.Counter(classes)))
    return X, classes


def cosine_knn_graph(X_src: np.ndarray, X_tgt: np.ndarray, k: int = 10) -> torch.Tensor:
    sn = X_src / (np.linalg.norm(X_src, axis=1, keepdims=True) + 1e-8)
    tn = X_tgt / (np.linalg.norm(X_tgt, axis=1, keepdims=True) + 1e-8)
    sim = tn @ sn.T
    kk = min(k, sim.shape[1])
    adj = np.zeros_like(sim)
    for i in range(sim.shape[0]):
        top = np.argsort(sim[i])[-kk:]
        adj[i, top] = np.maximum(sim[i, top], 0.0) + 1e-4
    return torch.tensor(adj, dtype=torch.float32)


class PatientGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.heads = heads
        self.hdim = out_dim // heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_l = nn.Parameter(torch.Tensor(1, heads, self.hdim))
        self.a_r = nn.Parameter(torch.Tensor(1, heads, self.hdim))
        nn.init.xavier_uniform_(self.a_l); nn.init.xavier_uniform_(self.a_r)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_tgt, x_src, mask_adj):
        ht = self.W(x_tgt).view(-1, self.heads, self.hdim)
        hs = self.W(x_src).view(-1, self.heads, self.hdim)
        el = (ht * self.a_l).sum(dim=-1)
        er = (hs * self.a_r).sum(dim=-1)
        mask_bool = mask_adj > 0
        out_heads = []
        for hd in range(self.heads):
            e = F.leaky_relu(el[:, hd:hd+1] + er[:, hd:hd+1].T, 0.2).masked_fill(~mask_bool, -1e9)
            alpha = self.drop(F.softmax(e, dim=1))
            out_heads.append(alpha @ hs[:, hd, :])
        return F.elu(self.norm(torch.cat(out_heads, dim=-1) + self.skip(x_tgt)))


class InductivePatientGAT(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.g1 = PatientGATLayer(in_dim, hidden, heads=4)
        self.g2 = PatientGATLayer(hidden, hidden, heads=4)
        self.clf = nn.Sequential(nn.Dropout(0.25), nn.Linear(hidden + in_dim, 16), nn.ELU(), nn.Linear(16, 1))

    def forward_inductive(self, x_tgt, x_tr, adj_tt, adj_tr):
        h_tr1 = self.g1(x_tr, x_tr, adj_tr)
        h_tgt1 = self.g1(x_tgt, x_tr, adj_tt)
        h_tgt2 = self.g2(h_tgt1, h_tr1, adj_tt)
        return self.clf(torch.cat([h_tgt2, x_tgt], dim=-1)).squeeze(-1)


def bootstrap_ci(y, p, n_boot=600):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def run_binary_task(X_all, classes, pos_lbl, neg_lbl, top_k=150):
    mask = (classes == pos_lbl) | (classes == neg_lbl)
    X = X_all[mask]
    y = (classes[mask] == pos_lbl).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_gat = np.zeros(len(y), dtype=np.float64)
    oof_lr = np.zeros(len(y), dtype=np.float64)
    covered = []

    for fi, (tr, te) in enumerate(skf.split(X, y)):
        Xtr_raw, ytr = X[tr], y[tr]
        Xte_raw = X[te]

        # Strictly inside-fold variance selection + scaling
        sel = np.argsort(np.var(Xtr_raw, axis=0))[-min(top_k, Xtr_raw.shape[1]):]
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr_raw[:, sel]).astype(np.float32)
        Xte = sc.transform(Xte_raw[:, sel]).astype(np.float32)

        # Baseline L2 Logistic
        lr = LogisticRegression(C=0.1, max_iter=500, random_state=SEED + fi).fit(Xtr, ytr)
        oof_lr[te] = lr.predict_proba(Xte)[:, 1]

        # Inductive Patient-GAT
        adj_tr = cosine_knn_graph(Xtr, Xtr, k=10)
        adj_te = cosine_knn_graph(Xtr, Xte, k=10)
        xt_tr, xt_te = torch.from_numpy(Xtr), torch.from_numpy(Xte)
        yt_tr = torch.tensor(ytr, dtype=torch.float32)

        torch.manual_seed(SEED + fi)
        mod = InductivePatientGAT(Xtr.shape[1], hidden=32)
        pw = torch.tensor([float((ytr == 0).sum()) / max(1.0, float((ytr == 1).sum()))])
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.AdamW(mod.parameters(), lr=3.5e-3, weight_decay=2e-3)
        mod.train()
        for _ in range(55):
            opt.zero_grad()
            crit(mod.forward_inductive(xt_tr, xt_tr, adj_tr, adj_tr), yt_tr).backward()
            opt.step()
        mod.eval()
        with torch.no_grad():
            p_te = torch.sigmoid(mod.forward_inductive(xt_te, xt_tr, adj_te, adj_tr)).numpy()
        oof_gat[te] = p_te

        # Held-out Split-Conformal calibration (alpha = 0.10)
        sub_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED + 100 + fi)
        c_tr, c_va = next(sub_skf.split(Xtr, ytr))
        adj_ctr = cosine_knn_graph(Xtr[c_tr], Xtr[c_tr], k=10)
        adj_cva = cosine_knn_graph(Xtr[c_tr], Xtr[c_va], k=10)
        torch.manual_seed(SEED + 200 + fi)
        cm = InductivePatientGAT(Xtr.shape[1], hidden=32)
        pwc = torch.tensor([float((ytr[c_tr] == 0).sum()) / max(1.0, float((ytr[c_tr] == 1).sum()))])
        oc = torch.optim.AdamW(cm.parameters(), lr=3.5e-3, weight_decay=2e-3)
        cm.train()
        for _ in range(55):
            oc.zero_grad()
            nn.BCEWithLogitsLoss(pos_weight=pwc)(cm.forward_inductive(torch.from_numpy(Xtr[c_tr]), torch.from_numpy(Xtr[c_tr]), adj_ctr, adj_ctr), torch.tensor(ytr[c_tr], dtype=torch.float32)).backward()
            oc.step()
        cm.eval()
        with torch.no_grad():
            p_cal = torch.sigmoid(cm.forward_inductive(torch.from_numpy(Xtr[c_va]), torch.from_numpy(Xtr[c_tr]), adj_cva, adj_ctr)).numpy()
        nonconf = np.where(ytr[c_va] == 1, 1.0 - p_cal, p_cal)
        q_hat = float(np.quantile(nonconf, min(1.0, 0.90 * (1.0 + 1.0 / len(nonconf)))))
        for yt_v, pt_v in zip(y[te], p_te):
            ps = []
            if (1.0 - pt_v) <= q_hat: ps.append(1)
            if pt_v <= q_hat: ps.append(0)
            covered.append(1 if int(yt_v) in ps else 0)

    return {
        "task": f"{pos_lbl} vs. {neg_lbl}",
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_total": int(len(y)),
        "lr_auroc": round(float(roc_auc_score(y, oof_lr)), 4),
        "gat_auroc": round(float(roc_auc_score(y, oof_gat)), 4),
        "gat_ci95": list(bootstrap_ci(y, oof_gat)),
        "gat_accuracy": round(float(accuracy_score(y, (oof_gat >= 0.5).astype(int))), 4),
        "gat_brier": round(float(brier_score_loss(y, oof_gat)), 4),
        "conformal_coverage_90": round(float(np.mean(covered)), 4),
    }


def draw_fig(res_list, pdf_p: Path, png_p: Path):
    pdfmetrics.registerFont(TTFont("TNR", "/System/Library/Fonts/Supplemental/Times New Roman.ttf"))
    pdfmetrics.registerFont(TTFont("TNRB", "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"))
    W, H = 468.0, 260.0
    c = canvas.Canvas(str(pdf_p), pagesize=(W, H))
    c.setFillColor(WHITE); c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(NAVY); c.setFont("TNRB", 14.0)
    c.drawString(12, H - 24, "GSE45291 Differential Autoimmune Validation (Patient-GAT vs. LR)")
    c.setStrokeColor(NAVY); c.setLineWidth(0.9); c.line(12, H - 31, W - 12, H - 31)

    rows = []
    for r in res_list:
        rows.append({"label": f"LR {r['task']}", "val": r["lr_auroc"], "ci": None, "txt": f"{r['lr_auroc']:.3f} (Baseline)"})
        rows.append({"label": f"GAT {r['task']}", "val": r["gat_auroc"], "ci": r["gat_ci95"], "txt": f"{r['gat_auroc']:.3f} [{r['gat_ci95'][0]:.2f}, {r['gat_ci95'][1]:.2f}]"})

    ax_l, ax_r = 160.0, 336.0
    x_min, x_max, x_ref = 0.50, 1.00, 0.85
    def xp(v): return ax_l + (max(x_min, min(x_max, v)) - x_min) / (x_max - x_min) * (ax_r - ax_l)
    y_top, y_bot = H - 62.0, 56.0
    step_y = (y_top - y_bot) / len(rows)
    bar_h = 20.0

    c.setFont("TNR", 14.0)
    for tick in (0.50, 0.70, 0.85, 1.00):
        tx = xp(tick)
        c.saveState()
        c.setStrokeColor(CRIMSON if tick == x_ref else GRID_COL)
        c.setLineWidth(1.2 if tick == x_ref else 0.7)
        if tick == x_ref: c.setDash(4, 3)
        c.line(tx, y_bot - 6, tx, y_top + 10); c.restoreState()
        c.setFillColor(CRIMSON if tick == x_ref else INK)
        c.drawCentredString(tx, y_bot - 22, f"{tick:.2f}")

    c.setFillColor(NAVY); c.setFont("TNRB", 14.0)
    c.drawCentredString((ax_l + ax_r) / 2.0, 14, "Out-of-Fold AUROC (Ref = 0.85)")
    c.drawRightString(W - 12, y_top + 14, "AUROC [95% CI]")

    xr = xp(x_ref)
    for i, r in enumerate(rows):
        yc = y_top - (i + 0.45) * step_y
        y0 = yc - bar_h / 2.0
        c.setFillColor(NAVY); c.setFont("TNRB", 14.0); c.drawRightString(ax_l - 8, yc - 5, r["label"])
        xe = min(xp(r["val"]), xr)
        c.saveState(); p = c.beginPath(); p.rect(ax_l, y0, xe - ax_l, bar_h); c.clipPath(p, 0, 0)
        c.linearGradient(ax_l, yc, xr, yc, (NAVY, BLUE_LT), extend=False); c.restoreState()
        if r["val"] > x_ref:
            xv = xp(r["val"])
            c.saveState(); p2 = c.beginPath(); p2.rect(xr, y0, xv - xr, bar_h); c.clipPath(p2, 0, 0)
            c.linearGradient(xr, yc, xv, yc, (TEAL_LT, TEAL), extend=False); c.restoreState()
            c.setStrokeColor(WHITE); c.setLineWidth(0.9); c.line(xr, y0, xr, y0 + bar_h)
        if r["ci"]:
            lo, hi = xp(r["ci"][0]), xp(r["ci"][1])
            c.setStrokeColor(WHITE); c.setLineWidth(2.8); c.line(lo, yc, hi, yc); c.line(lo, yc-4.5, lo, yc+4.5); c.line(hi, yc-4.5, hi, yc+4.5)
            c.setStrokeColor(NAVY); c.setLineWidth(1.3); c.line(lo, yc, hi, yc); c.line(lo, yc-4.0, lo, yc+4.0); c.line(hi, yc-4.0, hi, yc+4.0)
        c.setFillColor(INK); c.setFont("TNRB", 14.0); c.drawRightString(W - 12, yc - 5, r["txt"])

    c.showPage(); c.save()
    d = fitz.open(str(pdf_p))
    d[0].get_pixmap(dpi=180).save(str(png_p))
    assert sum(1 for pg in d for b in pg.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l.get("spans", []) if s.get("color", 1) == 0) == 0


def main():
    X, classes = parse_gse45291()
    res = []
    if (classes == "RA").sum() >= 10 and (classes == "HC").sum() >= 10:
        res.append(run_binary_task(X, classes, "RA", "HC"))
    if (classes == "RA").sum() >= 10 and (classes == "SLE").sum() >= 10:
        res.append(run_binary_task(X, classes, "RA", "SLE"))
    assert res, "Could not identify valid RA/HC or RA/SLE groups in GSE45291!"

    out = {"accession": "GSE45291", "tasks": res}
    (OUT_DIR / "gse45291_differential_gat_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    tex = [
        "% Auto-generated from GSE45291 RA vs HC & RA vs SLE Differential Patient-GAT (Class [A])",
        "\\begin{tabular}{|l|c|c|c|c|}",
        "\\hline",
        "\\textbf{Task (GSE45291)} & \\textbf{Pos / Neg} & \\textbf{Patient-GAT AUROC [95\\% CI]} & \\textbf{LR AUROC} & \\textbf{Acc / Cov.} \\\\",
        "\\hline\\hline",
    ]
    for r in res:
        tex.append(
            f"{r['task']} & {r['n_pos']} / {r['n_neg']} & {r['gat_auroc']:.4f} [{r['gat_ci95'][0]:.2f}, {r['gat_ci95'][1]:.2f}] & "
            f"{r['lr_auroc']:.4f} & {100*r['gat_accuracy']:.1f}\\% / {100*r['conformal_coverage_90']:.1f}\\% \\\\ \\hline"
        )
    tex.append("\\end{tabular}")
    (OUT_DIR / "table_gse45291_differential.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    draw_fig(res, OUT_DIR / "fig_gse45291_ra_vs_sle_gat.pdf", OUT_DIR / "fig_gse45291_ra_vs_sle_gat_180dpi.png")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
