"""Addition 6 of the run plan: least squares of Y on D and all 200 predictors, settings 3 and 4, on the datasets of the main run. Usage: python least_squares_check.py REPS OUT.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pilotB as pb
out = {}
for c in (3, 4):
    T = []
    for r in range(int(sys.argv[1])):
        d = pb.data(c, r); n = len(d["Y"]); W = np.column_stack([np.ones(n), d["X"]]); Q, _ = np.linalg.qr(W); v = d["D"] - Q @ (Q.T @ d["D"]); u = d["Y"] - Q @ (Q.T @ d["Y"])
        t = (v @ u) / (v @ v); e = u - t * v; T.append((t, np.sqrt(e @ e / (n - 202) / (v @ v)), np.sqrt(np.mean((v * e) ** 2) / n) / np.mean(v**2)))
    T = np.array(T); h = np.abs(T[:, 0] - .5) <= pb.Z * T[:, 1]; k = np.abs(T[:, 0] - .5) <= pb.Z * T[:, 2]
    out[c] = dict(bias=T[:, 0].mean() - .5, spread=T[:, 0].std(ddof=1), mean_se=T[:, 1].mean(), coverage=100 * h.mean(), mean_se_uncorrected=T[:, 2].mean(), coverage_uncorrected=100 * k.mean(), length=2 * pb.Z * T[:, 1].mean())
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
