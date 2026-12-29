"""Addition of 28 December 2026: coverage of the debiased lasso when the nodewise penalty is 1, 1/2 or 1/4 of sqrt(log p / n)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, os, numpy as np, pilotA as P
from multiprocessing import Pool
def run(g):
    n, p = g["n"], g["p"]; j0 = P.support(p, g["s"])[g["s"] // 2]; out = []
    for r in range(500):
        X, y, beta, eps, f, h = P.data(g, r); b, _ = P.fit(X, y, .8 * np.sqrt(2 * np.log(p) / n)); e = y - X @ b
        for m in (1., .5, .25):
            for j in (j0, j0 + 1):
                z = X[:, j] - X @ P.fit(X, X[:, j].copy(), m * np.sqrt(np.log(p) / n), tol=1e-9, skip=j)[0]; d = z @ X[:, j]
                out.append((g["c"], r, m, j == j0, abs(b[j] + z @ e / d - beta[j]) <= P.Z * np.sqrt(z @ z) / abs(d), 2 * P.Z * np.sqrt(z @ z) / abs(d)))
    return out
if __name__ == "__main__":
    import csv
    with Pool(2) as q: R = [x for a in q.imap(run, P.GRID) for x in a]
    A = np.array(R, float); w = csv.writer(open(sys.argv[1], "w")); w.writerow("c n p s r multiplier coverage mcse median_length".split())
    for g in P.GRID:
        for m in (1., .5, .25):
            k = (A[:, 0] == g["c"]) & (A[:, 2] == m); u = A[k]; per = u[:, 4].reshape(-1, 2).mean(1)
            w.writerow([g["c"], g["n"], g["p"], g["s"], g["r"], m, per.mean(), per.std(ddof=1) / np.sqrt(len(per)), np.median(u[:, 5])])
