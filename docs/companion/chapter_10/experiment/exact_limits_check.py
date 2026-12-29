"""Compares conditional limits (ours and selectiveInference's) with 60-digit arithmetic. Usage: python exact_limits_check.py R_conditional_check.csv OUT.json"""
import json, sys, numpy as np, pandas as pd, mpmath as mp
mp.mp.dps = 60; o = pd.read_csv(sys.argv[1]); neg = o.sign < 0; cl = lambda a: np.clip(a, -1e6, 1e6)
vl, vu = np.where(neg, -o.R_vup, o.R_vlo), np.where(neg, -o.R_vlo, o.R_vup); fin = np.isfinite(o.R_lo) & np.isfinite(o.R_hi); g = np.maximum(abs(o.R_lo - o.lo), abs(o.R_hi - o.hi)) / o.se
def S(x, mu, l, h):
    x, mu = mp.mpf(x), mp.mpf(mu); s = 1 if mu < x else -1
    Q = lambda a: mp.erfc(s * (a - mu) / mp.sqrt(2)) / 2 if mp.isfinite(a) else mp.mpf(0 if a * s > 0 else 1)
    return (Q(x) - Q(mp.mpf(h))) / (Q(mp.mpf(l)) - Q(mp.mpf(h)))
err = lambda r, a, b: float(max(abs(S(r.est / r.se, r[a] / r.se, r.vlo / r.se, r.vup / r.se) - mp.mpf("0.025")), abs(S(r.est / r.se, r[b] / r.se, r.vlo / r.se, r.vup / r.se) - mp.mpf("0.975"))))
ours = [err(r, "lo", "hi") for _, r in o[fin].iterrows()]; big = o[fin & (g > .03)]; theirs = [err(r, "R_lo", "R_hi") for _, r in big.iterrows()]
json.dump(dict(intervals=len(o), finite=int(fin.sum()), truncation_gap=float(max(abs(cl(vl) - cl(o.vlo)).max(), abs(cl(vu) - cl(o.vup)).max())), limits_differ_over_003se=len(big), largest_gap_se=float(g[fin].max()),
    our_tail_error=max(ours), package_tail_error=max(theirs), infinite_in_R=int((~fin).sum()), beyond_100se_ours=int(((o.lo < -100 * o.se) | (o.hi > 100 * o.se)).sum())), open(sys.argv[2], "w"), indent=1); print(open(sys.argv[2]).read())
