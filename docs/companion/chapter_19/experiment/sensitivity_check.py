"""The sensitivity bound in settings 10 and 11, where the hidden variable is known. Usage: python sensitivity_check.py RESULTS_FOLDER TRUTH.json OUT.csv"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pilotB as pb; from graduation import robustness
def truth(a, b):
    x, w = np.polynomial.legendre.leggauss(60); x, w = (x + 1) / 2, w / 2; A, B = (z.ravel() for z in np.meshgrid(x, x)); W = np.outer(w, w).ravel(); u, v = np.polynomial.hermite_e.hermegauss(80); v = v / v.sum()
    m = pb.expit((1.5 * (A - .5) + B - .5)[:, None] + a * u); s = m @ v; u1, u0 = (m * u) @ v / s, -(m * u) @ v / (1 - s); bias = b * (W @ (u1 - u0)); long, short = W @ ((1 / m + 1 / (1 - m)) @ v), W @ (1 / s + 1 / (1 - s))
    vy = 1 + b * b * (W @ (s * (((m * u * u) @ v) / s - u1**2) + (1 - s) * ((((1 - m) * u * u) @ v) / (1 - s) - u0**2))); y, d, S = (vy - 1) / vy, 1 - short / long, np.sqrt(vy * short); B_ = S * np.sqrt(y * d / (1 - d))
    return dict(short=1.5 + bias, bias=bias, cf_y=y, cf_d=d, S=S, bound=B_, rho=bias / B_, rv=robustness(1.5 + bias, S), varY_short=vy, nu2_short=short, nu2_long=long)
T = {str(c): truth(pb.SET[c]["a"], pb.SET[c]["b"]) for c in (10, 11)}; json.dump(T, open(sys.argv[2], "w"), indent=1); rows = []
for c in (10, 11):
    e = np.load(os.path.join(sys.argv[1], f"set{c}.npz"))["est"]; t = T[str(c)]; k = np.sqrt(t["cf_y"] * t["cf_d"] / (1 - t["cf_d"]))
    for b, l in enumerate(pb.LEARN):
        x = e[:, 1, b, 0]; x = x[np.isfinite(x[:, 6])]
        if len(x) < 1000: continue
        B_ = x[:, 6] * k; gap = np.abs(x[:, 0] - 1.5); rows.append(dict(setting=c, learner=l, bias=x[:, 0].mean() - 1.5, bound=B_.mean(), covered_point=100 * np.mean(gap <= B_), covered=100 * np.mean(gap <= B_ + pb.Z * x[:, 1]), rv=np.mean([robustness(p, q) for p, q in zip(x[:, 0], x[:, 6])]), n=len(x), true_bias=t["bias"], true_bound=t["bound"]))
o = pd.DataFrame(rows); o.to_csv(sys.argv[3], index=False, float_format="%.6g"); print(o.round(3).to_string())
