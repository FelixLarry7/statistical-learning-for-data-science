"""Repeats six published pooled effects of the Graduation study, and ranks households by their village's assignment share.
Usage: python published_check.py pooled_hh.csv OUT.csv     Published values: Banerjee et al. (2015a), Table 3."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
hh = pd.read_csv(sys.argv[1], low_memory=False); PUB = {"ctotal_pcmonth": (.122, .120), "index_foodsecurity": (.107, .113), "asset_index": (.258, .249)}
CB = [c for c in hh.columns if c.startswith("control_") and "dcountry" not in c]; rows = []
def within(a, f): k = f.max() + 1; return a - (np.array([np.bincount(f, a[:, j], k) for j in range(a.shape[1])]) / np.bincount(f)).T[f]
for v, p in PUB.items():
    for w, q in zip(("_end", "_fup"), p):
        y = hh[v + w].copy()
        for c in hh.country.unique(): i = hh.country == c; k = i & (hh.treatment == 0); y[i] = (y[i] - y[k].mean()) / y[k].std()      # units of the control group in each country
        ok = y.notna() & hh.rand_unit.notna(); d = hh[ok]; b = d[v + "_bsl"]; C = d[CB].fillna(0).to_numpy(float); C = C[:, C.std(0) > 0]
        X = np.column_stack([d.treatment, b.fillna(0), d.get("m_" + v + "_bsl", b.isna()).fillna(0).astype(float), C]); f = pd.factorize(d.country.astype(str) + "_" + d.geo_cluster.astype(str))[0]
        Z, u = within(X, f), within(y[ok].to_numpy()[:, None], f)[:, 0]; r = np.linalg.qr(Z)[1]; Z = Z[:, np.abs(np.diag(r)) > 1e-8 * np.abs(np.diag(r)).max()]; A = np.linalg.pinv(Z.T @ Z); t = A @ (Z.T @ u); e = u - Z @ t
        s = pd.DataFrame(Z * e[:, None]).groupby(d.rand_unit.to_numpy()).sum().to_numpy(); J, n = len(s), len(u); V = A @ (s.T @ s) @ A * J / (J - 1) * (n - 1) / (n - Z.shape[1]); rows.append((v + w, q, t[0], np.sqrt(V[0, 0]), n))
o = pd.DataFrame(rows, columns=["outcome", "published", "here", "standard_error", "households"]); o.to_csv(sys.argv[2], index=False, float_format="%.6g"); print(o.round(3).to_string())
g = hh[(hh.country == 2) & ((hh.treatment == 1) | (hh.spillover_treat == 1))].copy(); g["share"] = g.groupby("geo").treatment.transform("mean"); g = g[g.asset_index_fup.notna()]; print("area under the curve, village share alone: %.3f" % roc_auc_score(g.treatment, g.share))
