"""Summaries of Pilot A: prediction, selection, inference and settings tables with Monte Carlo standard errors."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os, sys, pickle, numpy as np, pandas as pd, pilotA as P, tnormal as TN
def mean_se(x): x = x[np.isfinite(x)]; return x.mean(), x.std(ddof=1) / np.sqrt(len(x)), len(x)
def main(D, O):
    pred, inf, sett = [], [], []
    for g in P.GRID:
        f = f"{D}/s{g['c']:02d}.pkl"
        if not os.path.exists(f): continue
        d = pickle.load(open(f, "rb")); R, C = d["res"], d["C"]; base = dict(setting=g["c"], n=g["n"], p=g["p"], s=g["s"], r=g["r"]); L = R["lasso_cv"][:C, 0]
        for m in ("ols", "ridge_cv", "lasso_cv", "enet_cv", "ols_cv", "lasso_fixed", "ols_fixed"):
            if m not in R: continue
            x = R[m][:C]; a, se, k = mean_se(x[:, 0]); ok = np.isfinite(x[:, 0]); rt = x[ok, 0].mean() / L[ok].mean(); e = (x[ok, 0] - rt * L[ok]) / L[ok].mean()
            row = dict(base, estimator=m, reps=k, risk=a, risk_mcse=se, ratio_to_lasso=rt, ratio_mcse=e.std(ddof=1) / np.sqrt(k), coef_error=mean_se(x[:, 1])[0], insample=mean_se(x[:, 2])[0])
            if m in ("lasso_cv", "enet_cv", "lasso_fixed"): row.update(selected=np.nanmean(x[:, 3]), false=np.nanmean(x[:, 4]), false_mcse=mean_se(x[:, 4])[1], exact=np.nanmean(x[:, 5]))
            pred.append(row)
        b = R["bound"]; lc = R["lasso_cv"][:C]; ec = R["enet_cv"][:C]; rc = R["ridge_cv"][:C]; lf = R["lasso_fixed"]
        sett.append(dict(base, seconds=round(d["sec"], 1), lam_fixed=.8 * np.sqrt(2 * np.log(g["p"]) / g["n"]), p_fixed_ge_noise=b[:, 0].mean(), p_cv_ge_noise=(lc[:, 7] >= b[:C, 3]).mean(),
            bound_ratio_max_when_A15=np.nanmax(np.where(b[:, 0] == 1, b[:, 1], np.nan)), bound_breaches=int(((b[:, 0] == 1) & (b[:, 1] > 1)).sum()), kkt_max=max(b[:, 2].max(), np.nanmax(lc[:, 8]), np.nanmax(ec[:, 8])),
            exact_fixed=lf[:, 5].mean(), false_fixed=lf[:, 4].mean(), none_selected=(lf[:, 3] == 0).mean(), edge_lasso=(lc[:, 6] == 49).mean(), edge_enet=(ec[:, 6] == 49).mean(), edge_ridge_low=(rc[:, 4 - 1] == 49).mean(), edge_ridge_high=(rc[:, 3] == 0).mean()))
        ci = d["ci"]
        for nm, code in (("ordinary", 0), ("split", 1), ("conditional", 0), ("debiased", 2), ("full_ls", 3)):
            q = ci[ci[:, 1] == code]
            if not len(q): continue
            if nm == "conditional": lo, hi = TN.interval(q[:, 4], q[:, 5], q[:, 7], q[:, 8])
            else: lo, hi = q[:, 4] - P.Z * q[:, 5], q[:, 4] + P.Z * q[:, 5]
            ok = (lo <= q[:, 6]) & (q[:, 6] <= hi); w = hi - lo; se = q[:, 5]; far = (lo < -100 * se) | (hi > 100 * se)
            for grp, k in (("all", np.ones(len(q), bool)), ("null", q[:, 3] == 0), ("active", q[:, 3] == 1)):
                if not k.any(): continue
                r = q[k, 0].astype(int); a = np.bincount(r, ok[k]); m = np.bincount(r); a, m = a[m > 0], m[m > 0]; cv = a.sum() / m.sum()
                inf.append(dict(base, method=nm, group=grp, coverage=cv, mcse=np.sqrt(((a - cv * m) ** 2).sum() / m.sum() ** 2 * len(m) / max(len(m) - 1, 1)), intervals=int(k.sum()), reps=len(m),
                    median_length=np.median(w[k]), beyond_100se=far[k].mean(), excludes_zero=((lo[k] > 0) | (hi[k] < 0)).mean()))
    pd.DataFrame(pred).to_csv(O + "pilotA_prediction.csv", index=False); pd.DataFrame(inf).to_csv(O + "pilotA_inference.csv", index=False); pd.DataFrame(sett).to_csv(O + "pilotA_settings.csv", index=False)
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
