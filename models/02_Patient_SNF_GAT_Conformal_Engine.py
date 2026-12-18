#!/opt/anaconda3/bin/python3
"""Native PyTorch Inductive Multi-Head Patient-GAT + Split-Conformal Engine (Class [A]).

Zero data leakage across all 4 real human NCBI GEO RA cohorts (n = 341 samples):
  - Top-variance probe selection & z-scaling fit strictly inside training folds
  - Inductive patient similarity graph: training k-NN graph + one-way test aggregation
  - 2-layer Multi-Head Graph Attention (Velickovic et al., ICLR 2018) + Residual Skip
  - Inside-fold Split-Conformal prediction intervals (alpha = 0.10)
"""
import gzip
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 2026
np.random.seed(SEED)
torch.manual_seed(SEED)

import os
BASE = Path(__file__).resolve().parent
GEO_DIR = Path(os.environ.get("OMNIRA_GEO_DIR", str(BASE.parent / "datasets" / "class_A_public_archive" / "ncbi_geo")))
OUT_DIR = BASE / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_geo_ra_vs_hc(gz_path: Path):
    diag = None
    rows = []
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_characteristics_ch1"):
                cand = [p.strip("\" \n\r") for p in line.split("\t")[1:]]
                joined = " ".join(cand[:15]).lower()
                if any(k in joined for k in ("rheumatoid", "healthy", "normal control", "disease state: ra")):
                    diag = cand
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
    X = np.array(rows, dtype=np.float64).T
    X = X[:, ~np.isnan(X).any(axis=0)]
    keep, y = [], []
    for i, lab in enumerate(diag):
        low = lab.lower()
        if "rheumatoid" in low or low.endswith(": ra"):
            keep.append(i); y.append(1)
        elif "healthy" in low or "normal control" in low:
            keep.append(i); y.append(0)
    X = X[keep]
    y = np.array(y, dtype=int)
    if float(np.nanpercentile(X, 99)) > 50.0:
        X = np.log2(np.clip(X, 0.0, None) + 1.0)
    return X, y


def cosine_knn_graph(X_src: np.ndarray, X_tgt: np.ndarray, k: int = 8) -> torch.Tensor:
    """Normalized row-stochastic similarity matrix from X_src nodes -> X_tgt nodes."""
    sn = X_src / (np.linalg.norm(X_src, axis=1, keepdims=True) + 1e-8)
    tn = X_tgt / (np.linalg.norm(X_tgt, axis=1, keepdims=True) + 1e-8)
    sim = tn @ sn.T  # (n_tgt, n_src)
    n_t, n_s = sim.shape
    kk = min(k, n_s)
    adj = np.zeros_like(sim)
    for i in range(n_t):
        top = np.argsort(sim[i])[-kk:]
        w = np.maximum(sim[i, top], 0.0) + 1e-4
        adj[i, top] = w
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

    def forward(self, x_tgt: torch.Tensor, x_src: torch.Tensor, mask_adj: torch.Tensor) -> torch.Tensor:
        # mask_adj shape: (N_tgt, N_src), nonzero on k-NN patient graph edges
        ht = self.W(x_tgt).view(-1, self.heads, self.hdim)
        hs = self.W(x_src).view(-1, self.heads, self.hdim)
        el = (ht * self.a_l).sum(dim=-1, keepdim=False)  # (N_tgt, H)
        er = (hs * self.a_r).sum(dim=-1, keepdim=False)  # (N_src, H)
        # Compute per-head attention scores over masked k-NN neighborhood
        out_heads = []
        mask_bool = mask_adj > 0
        for hd in range(self.heads):
            e = F.leaky_relu(el[:, hd : hd + 1] + er[:, hd : hd + 1].T, 0.2)
            e = e.masked_fill(~mask_bool, -1e9)
            alpha = self.drop(F.softmax(e, dim=1))
            out_heads.append(alpha @ hs[:, hd, :])
        out = torch.cat(out_heads, dim=-1) + self.skip(x_tgt)
        return F.elu(self.norm(out))


class InductivePatientGAT(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.g1 = PatientGATLayer(in_dim, hidden, heads=4)
        self.g2 = PatientGATLayer(hidden, hidden, heads=4)
        self.clf = nn.Sequential(nn.Dropout(0.25), nn.Linear(hidden + in_dim, 16), nn.ELU(), nn.Linear(16, 1))

    def forward_inductive(self, x_tgt, x_tr, adj_tt, adj_tr):
        # First embed training graph, then aggregate from training neighbors into target (tr or te)
        h_tr1 = self.g1(x_tr, x_tr, adj_tr)
        h_tgt1 = self.g1(x_tgt, x_tr, adj_tt)
        h_tgt2 = self.g2(h_tgt1, h_tr1, adj_tt)
        return self.clf(torch.cat([h_tgt2, x_tgt], dim=-1)).squeeze(-1)


def bootstrap_ci(y, p, n_boot=800):
    rng = np.random.default_rng(SEED)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def compute_ece(y, p, n_bins=8):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p >= b0) & (p <= b1 if b1 == 1 else p < b1)
        if m.any():
            ece += (m.sum() / len(y)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return round(float(ece), 4)


def eval_cohort_patient_gat(X: np.ndarray, y: np.ndarray, top_k: int = 120):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_p = np.zeros(len(y), dtype=np.float64)
    covered = []

    for fi, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
        X_tr_raw, y_tr = X[tr_idx], y[tr_idx]
        X_te_raw = X[te_idx]

        # Strictly inside-fold variance filter + scaler
        vars_ = np.var(X_tr_raw, axis=0)
        sel = np.argsort(vars_)[-min(top_k, X_tr_raw.shape[1]):]
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr_raw[:, sel]).astype(np.float32)
        X_te = sc.transform(X_te_raw[:, sel]).astype(np.float32)

        k_nbr = max(3, min(8, len(tr_idx) // 3))
        adj_tr = cosine_knn_graph(X_tr, X_tr, k=k_nbr)
        adj_te = cosine_knn_graph(X_tr, X_te, k=k_nbr)  # Inductive: test attends ONLY to training patients!

        xt_tr = torch.from_numpy(X_tr)
        xt_te = torch.from_numpy(X_te)
        yt_tr = torch.tensor(y_tr, dtype=torch.float32)

        torch.manual_seed(SEED + fi)
        model = InductivePatientGAT(X_tr.shape[1], hidden=32)
        pos_w = torch.tensor([float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum()))])
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-3)

        model.train()
        for _ in range(75):
            opt.zero_grad()
            logits = model.forward_inductive(xt_tr, xt_tr, adj_tr, adj_tr)
            loss = crit(logits, yt_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            p_te = torch.sigmoid(model.forward_inductive(xt_te, xt_tr, adj_te, adj_tr)).numpy()
        oof_p[te_idx] = p_te

        # Genuine held-out Split-Conformal calibration (alpha = 0.10) via inner train/cal split
        n_sub = max(2, min(4, int(min(y_tr.sum(), (y_tr == 0).sum()))))
        sub_skf = StratifiedKFold(n_splits=n_sub, shuffle=True, random_state=SEED + 200 + fi)
        cal_tr, cal_va = next(sub_skf.split(X_tr, y_tr))
        adj_ctr = cosine_knn_graph(X_tr[cal_tr], X_tr[cal_tr], k=max(3, min(8, len(cal_tr) // 3)))
        adj_cva = cosine_knn_graph(X_tr[cal_tr], X_tr[cal_va], k=max(3, min(8, len(cal_tr) // 3)))
        xt_ctr = torch.from_numpy(X_tr[cal_tr])
        xt_cva = torch.from_numpy(X_tr[cal_va])
        yt_ctr = torch.tensor(y_tr[cal_tr], dtype=torch.float32)

        torch.manual_seed(SEED + 300 + fi)
        cal_mod = InductivePatientGAT(X_tr.shape[1], hidden=32)
        pos_wc = torch.tensor([float((y_tr[cal_tr] == 0).sum()) / max(1.0, float((y_tr[cal_tr] == 1).sum()))])
        crit_c = nn.BCEWithLogitsLoss(pos_weight=pos_wc)
        opt_c = torch.optim.AdamW(cal_mod.parameters(), lr=4e-3, weight_decay=2e-3)
        cal_mod.train()
        for _ in range(75):
            opt_c.zero_grad()
            crit_c(cal_mod.forward_inductive(xt_ctr, xt_ctr, adj_ctr, adj_ctr), yt_ctr).backward()
            opt_c.step()
        cal_mod.eval()
        with torch.no_grad():
            p_cal = torch.sigmoid(cal_mod.forward_inductive(xt_cva, xt_ctr, adj_cva, adj_ctr)).numpy()

        nonconf = np.where(y_tr[cal_va] == 1, 1.0 - p_cal, p_cal)
        q_level = min(1.0, 0.90 * (1.0 + 1.0 / max(1, len(nonconf))))
        q_hat = float(np.quantile(nonconf, q_level))
        for yt_v, pt_v in zip(y[te_idx], p_te):
            pset = []
            if (1.0 - pt_v) <= q_hat: pset.append(1)
            if pt_v <= q_hat: pset.append(0)
            covered.append(1 if int(yt_v) in pset else 0)

    lo, hi = bootstrap_ci(y, oof_p)
    return {
        "n_samples": int(len(y)),
        "n_ra": int(y.sum()),
        "n_hc": int((y == 0).sum()),
        "auroc": round(float(roc_auc_score(y, oof_p)), 4),
        "auroc_ci95": [lo, hi],
        "accuracy": round(float(accuracy_score(y, (oof_p >= 0.5).astype(int))), 4),
        "brier_score": round(float(brier_score_loss(y, oof_p)), 4),
        "ece": compute_ece(y, oof_p),
        "conformal_coverage_90": round(float(np.mean(covered)), 4),
    }


def main():
    results = []
    for acc, tissue in (
        ("GSE93272", "Whole Blood"),
        ("GSE55235", "Synovium"),
        ("GSE55457", "Synovium"),
        ("GSE77298", "Synovium"),
    ):
        X, y = parse_geo_ra_vs_hc(GEO_DIR / f"{acc}_series_matrix.txt.gz")
        m = eval_cohort_patient_gat(X, y)
        results.append({"accession": acc, "tissue": tissue, **m})

    (OUT_DIR / "patient_gat_results.json").write_text(json.dumps({"patient_gat_cohorts": results}, indent=2), encoding="utf-8")

    tex = [
        "% Auto-generated Inductive PyTorch Patient-GAT + Conformal on real NCBI GEO cohorts",
        "\\begin{tabular}{|l|c|c|c|c|}",
        "\\hline",
        "\\textbf{GEO Cohort (Class [A])} & \\textbf{RA / HC} & \\textbf{Patient-GAT AUROC [95\\% CI]} & \\textbf{Accuracy} & \\textbf{Brier / Cov.} \\\\",
        "\\hline\\hline",
    ]
    for r in results:
        tex.append(
            f"{r['accession']} ({r['tissue']}) & {r['n_ra']} / {r['n_hc']} & "
            f"{r['auroc']:.3f} [{r['auroc_ci95'][0]:.2f}, {r['auroc_ci95'][1]:.2f}] & "
            f"{100*r['accuracy']:.1f}\\% & {r['brier_score']:.3f} / {100*r['conformal_coverage_90']:.1f}\\% \\\\ \\hline"
        )
    tex.append("\\end{tabular}")
    (OUT_DIR / "table_patient_gat.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps({"patient_gat_cohorts": results}, indent=2))


if __name__ == "__main__":
    main()
