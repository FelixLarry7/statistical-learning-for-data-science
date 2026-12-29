"""Empirical example, Chapter 19: the Graduation programme in northern Ghana, assigned and unassigned households in the same villages.
Usage: python graduation.py pooled_hh.csv OUT.json     Data: Banerjee et al. (2015b), CC0 1.0."""
import sys, json, warnings, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
Z = 1.959963984540054
BASE = ["asset_index", "asset_prod_index", "asset_hh_index", "iagri_month", "ibusiness_month", "ipaidlabor_month", "ctotal_pcmonth", "cnonfood_pcmonth",
        "cfood_pcmonth", "cdurable_pcmonth", "index_foodsecurity", "fs_enoughfood", "fs_adultskip", "fs_wholeday", "fs_childskip", "loan_totalamt", "sav_totalamt"]
PLACE = ["control_min_market", "control_compounds", "control_g_hhsize", "control_assetindex"]

def sample(path):
    h = pd.read_csv(path, low_memory=False); h = h[(h.country == 2) & ((h.treatment == 1) | (h.spillover_treat == 1))].reset_index(drop=True)
    v = h.groupby("geo").treatment; h["share"], h["size"] = v.transform("mean"), v.transform("size"); return h

def folds(village, rng, K=5):
    u = np.unique(village); f = rng.permutation(np.arange(len(u)) % K); return f[np.searchsorted(u, village)]

def se(psi, group=None):
    psi = psi - psi.mean(); n = len(psi)
    if group is None: return psi.std() / np.sqrt(n)
    s = pd.Series(psi).groupby(group).sum().to_numpy(); J = len(s); return np.sqrt(s @ s * J / (J - 1)) / n

def fit(X, D, Y, fold, seed, known):
    n = len(Y); m, g1, g0 = np.empty(n), np.empty(n), np.empty(n); kw = dict(n_estimators=300, min_samples_leaf=10, max_features=1/3, n_jobs=1)
    for f in np.unique(fold):
        te, tr = fold == f, fold != f
        m[te] = RandomForestClassifier(random_state=seed, **kw).fit(X[tr], D[tr]).predict_proba(X[te])[:, 1]
        for d, g in ((1, g1), (0, g0)): g[te] = RandomForestRegressor(random_state=seed, **kw).fit(X[tr & (D == d)], Y[tr & (D == d)]).predict(X[te])
    out = {}
    for name, p in (("learned", np.clip(m, .05, .95)), ("known", known)):
        a = D / p - (1 - D) / (1 - p); r = Y - np.where(D == 1, g1, g0); out[name] = (g1 - g0 + a * r, np.mean(r**2), 2 * np.mean(1 / p + 1 / (1 - p)) - np.mean(a**2))
    return out, m, g1, g0

def robustness(theta, S):
    """Equal strength r in both equations at which the bound S * r / sqrt(1 - r) reaches |theta|."""
    q = (abs(theta) / S) ** 2; return float((-q + np.sqrt(q * q + 4 * q)) / 2)

def analyse(h, outcome, wave, reps=10, drop=()):
    y = outcome + wave; d = h[h[y].notna()].reset_index(drop=True); D, Y, vil = d.treatment.to_numpy(float), d[y].to_numpy(float), d.geo.to_numpy()
    cols = [c for c in [b + "_bsl" for b in BASE] + PLACE + ["share", "size"] if c not in drop]; X = d[cols].fillna(d[cols].median()).to_numpy(float); known = d.share.to_numpy()
    p = pd.Series(D).groupby(vil).transform("mean").to_numpy()                                   # share among observed households
    R = []
    for r in range(reps):
        o, m, g1, g0 = fit(X, D, Y, folds(vil, np.random.default_rng(19000 + r)), r, p); row = {"auc": roc_auc_score(D, m), "rmse_m": float(np.sqrt(np.mean((m - p) ** 2))), "lo": m.min(), "hi": m.max(),
              "r2": 1 - np.mean((Y - np.where(D == 1, g1, g0)) ** 2) / np.mean((Y - np.where(D == 1, Y[D == 1].mean(), Y[D == 0].mean())) ** 2)}
        for k, (psi, s2, nu2) in o.items(): row.update({k: psi.mean(), k + "_se": se(psi), k + "_vse": se(psi, vil), k + "_S": np.sqrt(s2 * nu2), k + "_s2": s2, k + "_nu2": nu2})
        R.append(row)
    R = pd.DataFrame(R); med = R.median(); out = {"outcome": y, "n": len(d), "assigned": int(D.sum()), "villages": int(len(np.unique(vil))), "seen": [int(len(d))], **{k: float(x) for k, x in med.items()}}
    for k in ("learned", "known"):
        for s in ("_se", "_vse"): out[k + s] = float(np.sqrt(np.median(R[k + s] ** 2 + (R[k] - med[k]) ** 2)))   # spread between splits added
        out[k + "_rv"] = robustness(out[k], out[k + "_S"]); out[k + "_rva"] = robustness(max(abs(out[k]) - 1.6448536 * out[k + "_vse"], 0), out[k + "_S"])
        out[k + "_range"] = [float(R[k].min()), float(R[k].max())]
    dm = lambda a: a - pd.DataFrame(a).groupby(vil).transform("mean").to_numpy()                   # least squares with village effects and the baseline value
    W = dm(np.column_stack([D, d[outcome + "_bsl"].fillna(0)])); b = np.linalg.solve(W.T @ W, W.T @ dm(Y[:, None])); e = dm(Y[:, None]) - W @ b; A = np.linalg.inv(W.T @ W); s = W * e
    G = pd.DataFrame(s).groupby(vil).sum().to_numpy(); out.update(ols=float(b[0, 0]), ols_se=float(np.sqrt((A @ (s.T @ s) @ A)[0, 0])), ols_vse=float(np.sqrt((A @ (G.T @ G) @ A)[0, 0] * len(G) / (len(G) - 1))))
    out["raw"] = float(Y[D == 1].mean() - Y[D == 0].mean()); return out

if __name__ == "__main__":
    h = sample(sys.argv[1]); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 10; res = {"households": len(h), "assigned": int(h.treatment.sum()), "villages": int(h.geo.nunique()), "share": [float(h.share.min()), float(h.share.max())]}
    for o in ("asset_index", "index_foodsecurity"):
        for w in ("_end", "_fup"): res[o + w] = analyse(h, o, w, reps); print(res[o + w], flush=True)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
