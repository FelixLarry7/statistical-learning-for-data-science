"""Writes replication 0 of every setting, with the solver's coefficients and conditional limits, for verify_solver.R. Usage: python export_for_R.py EXPORT_DIR"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, pilotA as P, tnormal as TN
E = sys.argv[1]; os.makedirs(E, exist_ok=True); rows, crow = [], []
for g in P.GRID:
    X, y, *_ = P.data(g, 0); n, p = X.shape; lam = .8 * np.sqrt(2 * np.log(p) / n); X.T.astype("<f8").tofile(f"{E}/X{g['c']}.bin"); y.astype("<f8").tofile(f"{E}/y{g['c']}.bin")
    bl, v1 = P.fit(X, y, lam); be, v2 = P.fit(X, y, lam, .5); br = X.T @ np.linalg.solve(X @ X.T + n * .5 * np.eye(n), y); np.concatenate([bl, be, br]).astype("<f8").tofile(f"{E}/b{g['c']}.bin"); rows.append((g["c"], n, p, lam, v1, v2))
    q = np.array(P.one(g, 0, False)[1]); q = q[q[:, 1] == 0]
    if len(q): L, U = TN.interval(q[:, 4], q[:, 5], q[:, 7], q[:, 8]); crow += [(g["c"], int(a[2]) + 1, a[4], a[5], a[7], a[8], l, u) for a, l, u in zip(q, L, U)]
pd.DataFrame(rows, columns="c n p lam kkt_lasso kkt_enet".split()).to_csv(E + "/meta.csv", index=False); pd.DataFrame(crow, columns="c var est se vlo vup lo hi".split()).to_csv(E + "/cond.csv", index=False)
