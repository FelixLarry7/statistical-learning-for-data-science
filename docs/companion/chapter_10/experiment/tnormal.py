"""Two-sided interval for the mean of a normal estimate observed inside [lo, hi] (Lee et al., 2016, pivot)."""
import numpy as np
from scipy.special import log_ndtr
def logdiff(a, b):
    """log{Phi(b) - Phi(a)} for a < b, stable in both tails."""
    f = a > 0; a, b = np.where(f, -b, a), np.where(f, -a, b)
    la, lb = log_ndtr(a), log_ndtr(b)
    with np.errstate(divide="ignore", invalid="ignore"): return lb + np.log1p(-np.exp(np.minimum(la - lb, 0.)))
def surv(x, mu, lo, hi):
    """P(Z > x) for Z ~ N(mu, 1) truncated to [lo, hi]; increasing in mu."""
    return np.exp(logdiff(x - mu, hi - mu) - logdiff(lo - mu, hi - mu))
def interval(est, se, lo, hi, alpha=.05, cap=1e4):
    """Bisection on the mean in standard-error units; ends beyond cap are returned as infinite."""
    x, l, h = est / se, lo / se, hi / se; out = []
    for t in (alpha / 2, 1 - alpha / 2):
        a, b = x - 10., x + 10.; w = 10.
        for _ in range(12):
            a = np.where(surv(x, a, l, h) > t, x - w, a); b = np.where(surv(x, b, l, h) < t, x + w, b); w *= 2.2
        for _ in range(80):
            m = (a + b) / 2; up = surv(x, m, l, h) < t; a = np.where(up, m, a); b = np.where(up, b, m)
        out.append((a + b) / 2)
    L, U = out; return np.where(L < x - cap, -np.inf, L) * se, np.where(U > x + cap, np.inf, U) * se
