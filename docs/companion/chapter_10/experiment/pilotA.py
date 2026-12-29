"""Pilot A, Chapter 10: prediction, selection and inference after regularisation.
Usage: python pilotA.py REPS CVREPS OUTDIR [settings...]     (seed 10^7 + 10^4 c + r, PCG64)"""
import os, sys, time, itertools
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import ctypes as ct, numpy as np
from scipy.signal import lfilter
from scipy.linalg import eigh, cho_factor, cho_solve
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ct.CDLL(os.path.join(HERE, "libmsplasso.so")); lib.path.restype = lib.cv.restype = ct.c_long
P = lambda a: None if a is None else a.ctypes.data_as(ct.c_void_p)
GRID = [dict(c=c, n=n, p=p, s=s, r=r) for c, (n, p, s, r) in
        enumerate(itertools.product((100, 200, 500), (50, 200, 1000), (5, 20), (0., .5, .9)))]
Z = 1.959963984540054

def path(X, y, L, rho=1., tol=1e-13, skip=-1):
    n, p = X.shape; L = np.ascontiguousarray(L, float); B = np.zeros((len(L), p))
    if lib.path(P(X), P(y), n, p, P(L), len(L), ct.c_double(rho), ct.c_double(tol), 200000, int(skip), P(B), None, None, 0, None) < 0:
        raise RuntimeError("no convergence")
    return B

def fit(X, y, lam, rho=1., tol=1e-13, skip=-1):
    """One solution at lam, reached by warm starts; returns coefficients and the optimality violation."""
    n, p = X.shape; c = X.T @ y / n
    if skip >= 0: c[skip] = 0
    top = np.abs(c).max() / rho
    b = np.zeros(p) if lam >= top else path(X, y, np.geomspace(top, lam, 12), rho, tol, skip)[-1]
    g = X.T @ (y - X @ b) / n - (1 - rho) * lam * b
    if skip >= 0: g[skip] = 0
    A = b != 0; v = np.abs(g[A] - rho * lam * np.sign(b[A])).max(initial=0.)
    return b, max(v, np.abs(g[~A]).max(initial=0.) - rho * lam)

def cv(X, y, fold, L, rho, tol=1e-4):
    e = np.zeros(len(L)); n, p = X.shape
    if lib.cv(P(X), P(y), n, p, P(fold), 10, P(L), len(L), ct.c_double(rho), ct.c_double(tol), 200000, P(e)) < 0: raise RuntimeError("cv")
    return e

def ridge_cv(X, y, fold, L):
    """Exact 10-fold error of ridge from one eigendecomposition: residual (I - H_ff)^{-1} r_f at penalty n_train * lam."""
    n, p = X.shape
    if p <= n: d2, V = eigh(X.T @ X); U = (X @ V) / np.sqrt(d2)
    else: d2, U = eigh(X @ X.T)
    Uy = U.T @ y; e = np.zeros(len(L))
    for f in range(10):
        i = fold == f; nt = n - i.sum(); Uf = U[i]
        for k, l in enumerate(L):
            w = d2 / (d2 + nt * l); r = y[i] - Uf @ (w * Uy)
            h = np.linalg.solve(np.eye(i.sum()) - (Uf * w) @ Uf.T, r); e[k] += h @ h
    k = int(e.argmin()); a = n * L[k]
    b = V @ ((V.T @ (X.T @ y)) / (d2 + a)) if p <= n else X.T @ (U @ (Uy / (d2 + a)))
    return b, k

def support(p, s): return ((np.arange(s) + .5) * p / s).astype(int)

def data(g, r):
    rng = np.random.default_rng(10**7 + 10**4 * g["c"] + r); n, p, s, rr = g["n"], g["p"], g["s"], g["r"]
    z = rng.standard_normal((n, p)); z[:, 1:] *= np.sqrt(1 - rr * rr); X = np.asfortranarray(lfilter([1.], [1., -rr], z, axis=1))
    beta = np.zeros(p); beta[support(p, s)] = .5; eps = rng.standard_normal(n)
    fold = rng.permutation(np.arange(n) % 10).astype(np.int32); half = rng.permutation(n)[: n // 2]
    return X, X @ beta + eps, beta, eps, fold, half

def risk(d, rr):
    """d' Sigma d with Sigma_ij = rr^|i-j|, in O(p)."""
    if rr == 0: return float(d @ d)
    return float(2 * d @ lfilter([1.], [1., -rr], d) - d @ d)

def one(g, r, do_cv):
    X, y, beta, eps, fold, half = data(g, r); n, p, rr = g["n"], g["p"], g["r"]; mu = y - eps; T = beta != 0
    lam = .8 * np.sqrt(2 * np.log(p) / n); out, ci = {}, []
    def ls(XX, yy, S): G = np.linalg.inv(XX[:, S].T @ XX[:, S]); return G, G @ (XX[:, S].T @ yy)
    def score(m, b, S=None):
        d = b - beta; out[m] = [risk(d, rr), float(d @ d), float(((X @ d) ** 2).mean())]
        if S is not None: out[m] += [S.sum(), (S & ~T).sum(), float((S == T).all())]
    b, v = fit(X, y, lam); S = np.flatnonzero(b); score("lasso_fixed", b, b != 0)
    noise = np.abs(X.T @ eps).max() / n; bound = 4 * lam * np.abs(beta).sum()
    out["bound"] = [float(lam >= noise), out["lasso_fixed"][2] / bound, v, noise]
    if 0 < len(S) < n:
        XS = X[:, S]; G, h = ls(X, y, S); tg = G @ (XS.T @ mu); se = np.sqrt(np.diag(G)); w = np.zeros(p); w[S] = h; score("ols_fixed", w)
        sg = np.sign(b[S]); D = sg[:, None] * G / np.diag(G)          # change of s_k b_k when the j-th least squares estimate moves by one
        a = -np.abs(b[S])[:, None]
        with np.errstate(divide="ignore", invalid="ignore"): q = a / D
        lo = h + np.where(D > 0, q, -np.inf).max(0); hi = h + np.where(D < 0, q, np.inf).min(0)
        for j in range(len(S)): ci.append([r, 0, S[j], T[S[j]], h[j], se[j], tg[j], lo[j], hi[j]])
    elif len(S) == 0: score("ols_fixed", np.zeros(p))
    h2 = np.setdiff1d(np.arange(n), half); S1 = np.flatnonzero(fit(np.asfortranarray(X[half]), y[half], .8 * np.sqrt(2 * np.log(p) / (n / 2)))[0])
    if 0 < len(S1) < len(h2):
        G, h = ls(X[h2], y[h2], S1); tg = G @ (X[h2][:, S1].T @ mu[h2]); se = np.sqrt(np.diag(G))
        for j in range(len(S1)): ci.append([r, 1, S1[j], T[S1[j]], h[j], se[j], tg[j], np.nan, np.nan])
    if p < n: G, bo = ls(X, y, np.arange(p)); so = np.sqrt(np.diag(G)); score("ols", bo)
    j0 = support(p, g["s"])[g["s"] // 2]; ln = np.sqrt(np.log(p) / n)     # two coefficients named in advance: an active one and its right neighbour
    for j in (j0, j0 + 1):
        gm, _ = fit(X, X[:, j].copy(), ln, skip=j); zj = X[:, j] - X @ gm; den = zj @ X[:, j]
        ci.append([r, 2, j, T[j], b[j] + zj @ (y - X @ b) / den, np.sqrt(zj @ zj) / abs(den), beta[j], np.nan, np.nan])
        if p < n: ci.append([r, 3, j, T[j], bo[j], so[j], beta[j], np.nan, np.nan])
    if do_cv:
        top = np.abs(X.T @ y).max() / n
        for nm, rho in (("lasso_cv", 1.), ("enet_cv", .5)):
            L = np.geomspace(top, (.05 if p < n else .1) * np.sqrt(2 * np.log(p) / n), 50) / rho; k = int(cv(X, y, fold, L, rho).argmin())
            bb, v = (np.zeros(p), 0.) if k == 0 else fit(X, y, L[k], rho); score(nm, bb, bb != 0); out[nm] += [k, L[k], v]
            if rho == 1.:
                SS = np.flatnonzero(bb); w = np.zeros(p)
                if 0 < len(SS) < n: w[SS] = ls(X, y, SS)[1]
                score("ols_cv", w)
        L = np.geomspace(100., 1e-3, 50); bb, k = ridge_cv(X, y, fold, L); score("ridge_cv", bb); out["ridge_cv"] += [k, L[k]]
    return out, ci

def job(a):
    g, rs, C = a; res, ci = [], []
    for r in rs: o, c = one(g, r, r < C); res.append(o); ci += c
    return res, ci

if __name__ == "__main__":
    import pickle; from multiprocessing import Pool
    B, C, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; os.makedirs(out, exist_ok=True); todo = [int(x) for x in sys.argv[4:]] or range(54)
    with Pool(2) as pool:
        for c in todo:
            f = os.path.join(out, f"s{c:02d}.pkl")
            if os.path.exists(f): continue
            g = GRID[c]; t = time.time(); R = pool.map(job, [(g, range(i, min(i + 10, B)), C) for i in range(0, B, 10)], chunksize=1)
            res = [o for a in R for o in a[0]]; ci = np.array([x for a in R for x in a[1]], float); names = sorted({k for o in res for k in o})
            d = {k: np.array([o[k] if k in o else [np.nan] * len(next(q[k] for q in res if k in q)) for o in res], float) for k in names}
            pickle.dump(dict(setting=g, B=B, C=C, res=d, ci=ci, sec=time.time() - t), open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); print(g, round(time.time() - t, 1), "s", flush=True)
