"""Pilot B, Chapter 19: bias and coverage of double machine learning, with and without cross-fitting.
Usage: python pilotB.py REPS OUTDIR [settings...]     (seed 2*10^7 + 10^4 c + r, PCG64)"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import ctypes as ct, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); lib = ct.CDLL(os.path.join(HERE, "libmsplearn3.so"))
lib.path.restype = lib.cv.restype = ct.c_long; lib.forest.restype = None
P = lambda a: None if a is None else a.ctypes.data_as(ct.c_void_p)
Z, FOLDS, KS, CLIPS, TREES = 1.959963984540054, 5, np.array([2, 15, 50], np.int32), (0.05, 0.01), 100
LEARN = ("nn2", "nn15", "nn50", "lasso", "forest", "true"); expit = lambda u: 1 / (1 + np.exp(-u))
SET = {1: dict(m="plr", n=500, kind="smooth"), 2: dict(m="plr", n=2000, kind="smooth"),
       3: dict(m="plr", n=500, kind="sparse"), 4: dict(m="plr", n=500, kind="dense"), 5: dict(m="plr", n=500, kind="varies"),
       6: dict(m="ate", n=500, kind="good"), 7: dict(m="ate", n=2000, kind="good"),
       8: dict(m="ate", n=500, kind="weak"), 9: dict(m="ate", n=2000, kind="weak"),
       10: dict(m="ate", n=500, kind="hidden", a=.5, b=.5), 11: dict(m="ate", n=500, kind="hidden", a=1., b=1.),
       12: dict(m="ate", n=500, kind="villages", villages=50)}
GH = np.polynomial.hermite_e.hermegauss(40); GH = (GH[0], GH[1] / GH[1].sum())      # nodes and weights for a standard normal

def hidden(X, a, b):
    """Propensity and outcome means given X alone when U ~ N(0,1) is left out."""
    u, w = GH; q = expit((1.5 * (X[:, 0] - .5) + X[:, 1] - .5)[:, None] + a * u); m = q @ w
    return m, b * (q * u) @ w / m, -b * (q * u) @ w / (1 - m)

def data(c, r):
    s = SET[c]; n = s["n"]; rng = np.random.default_rng(2 * 10**7 + 10**4 * c + r); fold = None; vil = None
    if s["m"] == "plr":
        if s["kind"] in ("sparse", "dense"):
            X = rng.standard_normal((n, 200)); b = np.zeros(200)
            if s["kind"] == "sparse": b[:5] = .5
            else: b[:] = np.sqrt(1.25 / 200)
            m = X @ b; g = X @ b; tau = np.full(n, .5); V = rng.standard_normal(n)
        else:
            X = rng.uniform(size=(n, 3)); m = np.sin(np.pi * X[:, 0]) + X[:, 1]; g = np.cos(np.pi * X[:, 0]) + X[:, 1] ** 2 + X[:, 2]
            V = rng.standard_normal(n); tau = np.full(n, .5)
            if s["kind"] == "varies": tau = X[:, 0].copy(); V = V * (.5 + X[:, 0])
        e = rng.standard_normal(n); D = m + V; Y = tau * D + g + e
        fold = rng.permutation(np.arange(n) % FOLDS).astype(np.int32)
        return dict(X=X, D=D, Y=Y, fold=fold, m=m, mu=tau * m + g, g=g + (tau - .5) * m, th0=.5)
    X = rng.uniform(size=(n, 3)); lin = 1.5 * (X[:, 0] - .5) + X[:, 1] - .5; base = 2 * X[:, 0] + X[:, 1] ** 2; eff = 1 + X[:, 2]
    if s["kind"] == "weak": m = expit(np.log(49) * (X[:, 0] + X[:, 1] - 1))
    else: m = expit(lin)
    g0, g1 = base, base + eff
    if s["kind"] == "hidden":
        U = rng.standard_normal(n); D = (rng.uniform(size=n) < expit(lin + s["a"] * U)).astype(float)
        Y = base + D * eff + s["b"] * U + rng.standard_normal(n); m, u1, u0 = hidden(X, s["a"], s["b"]); g1, g0 = g1 + u1, g0 + u0
    elif s["kind"] == "villages":
        J = s["villages"]; vil = np.repeat(np.arange(J), n // J); from scipy.special import ndtr
        a, w = rng.standard_normal(J)[vil], rng.standard_normal(J)[vil]
        D = (ndtr(np.sqrt(.5) * w + np.sqrt(.5) * rng.standard_normal(n)) < m).astype(float)
        Y = base + D * eff + np.sqrt(.3) * a + np.sqrt(.7) * rng.standard_normal(n)
    else:
        D = (rng.uniform(size=n) < m).astype(float); Y = base + D * eff + rng.standard_normal(n)
    fold = rng.permutation(np.arange(n) % FOLDS).astype(np.int32)
    out = dict(X=X, D=D, Y=Y, fold=fold, m=m, g0=g0, g1=g1)
    if vil is not None: out.update(vil=vil, vfold=rng.permutation(np.arange(J) % FOLDS)[vil].astype(np.int32))
    return out

def knn(X, T, ok, fold, cross):
    T = np.ascontiguousarray(T, float); X = np.asfortranarray(X); n, m = T.shape; o = np.empty((len(KS), n, m))
    lib.knn(P(X), n, X.shape[1], P(T), m, P(ok.astype(np.int32)), P(fold), int(cross), P(KS), len(KS), P(o)); return o

def basis(X):
    """Every product of powers up to total degree three, for three predictors; the predictors themselves otherwise."""
    if X.shape[1] > 10: return X
    a, b, c = X.T; return np.column_stack([a**i * b**j * c**k for i in range(4) for j in range(4 - i) for k in range(4 - i - j) if i + j + k])

def lasso(W, y, tr, inner):
    """Penalty by five-fold cross-validation inside the training cases, at the smallest error."""
    A = W[tr]; mu, sd = A.mean(0), A.std(0); A = np.asfortranarray((A - mu) / sd); yb = y[tr].mean(); r = y[tr] - yb; n, p = A.shape
    top = np.abs(A.T @ r).max() / n; q = 40 if p < 100 else 30; L = top * np.geomspace(1, .005 if p < 100 else .02, q); e = np.zeros(q); one, tol = ct.c_double(1.), ct.c_double(1e-7); loose = ct.c_double(1e-4); tol = ct.c_double(1e-6)
    if lib.cv(P(A), P(r), n, p, P(inner), 5, P(L), q, one, loose, 100000, P(e)) < 0: raise RuntimeError("cv")
    k = int(e.argmin()); B = np.zeros((k + 1, p))
    if lib.path(P(A), P(r), n, p, P(L), k + 1, one, tol, 100000, -1, P(B), None, None, 0, None) < 0: raise RuntimeError("path")
    return yb + ((W - mu) / sd) @ B[-1]

def logit(W, y, tr, inner):
    A = W[tr]; mu, sd = A.mean(0), A.std(0); A = (A - mu) / sd; t = y[tr]; n, p = A.shape
    top = np.abs(A.T @ (t - t.mean())).max() / n; L = top * np.geomspace(1, .01, 25); dev = np.zeros(25)
    def path(M, z, L, tol):
        M = np.asfortranarray(M); B = np.zeros((len(L), p + 1))
        if lib.logitl1(P(M), P(z), len(z), p, P(L), len(L), ct.c_double(tol), P(B)) < 0: raise RuntimeError("logit")
        return B
    for f in range(5):
        i = inner == f; B = path(A[~i], np.ascontiguousarray(t[~i]), L, 1e-3); e = A[i] @ B[:, :p].T + B[:, p]; dev += np.logaddexp(0, np.where(t[i][:, None] == 1, -e, e)).sum(0)
    b = path(A, t, L[:int(dev.argmin()) + 1], 1e-6)[-1]; return expit(((W - mu) / sd) @ b[:p] + b[p])

def forest(Xb, y, tr, te, seed):
    n, p = Xb.shape; tr, te = tr.astype(np.int32), te.astype(np.int32); o = np.empty(len(te))
    lib.forest(P(Xb), n, p, P(y), P(tr), len(tr), TREES, int(np.sqrt(p)), 5, ct.c_uint64(seed), P(te), len(te), P(o)); return o

def bins(X):
    q = np.quantile(X, np.arange(1, 32) / 32, axis=0); return np.asfortranarray(np.column_stack([np.searchsorted(q[:, j], X[:, j]) for j in range(X.shape[1])]).astype(np.uint8))

def nuisance(d, fold, cross, seed, targets):
    """targets: name -> (outcome, mask, binary). Returns learner -> name -> prediction for every case."""
    X = np.ascontiguousarray(d["X"]); n = len(X); W = basis(X); Xb = bins(X); out = {l: {} for l in LEARN[:5]}
    masks = {}
    for k, (y, ok, _) in targets.items(): masks.setdefault(ok.tobytes(), []).append(k)
    for ks in masks.values():
        ok = targets[ks[0]][1]; o = knn(X, np.column_stack([targets[k][0] for k in ks]), ok, fold, cross)
        for a, l in enumerate(LEARN[:3]):
            for j, k in enumerate(ks): out[l][k] = o[a, :, j]
    rng = np.random.default_rng([seed, 1 + cross])
    for k, (y, ok, binary) in targets.items():
        la, fo = np.empty(n), np.empty(n)
        for f in range(FOLDS if cross else 1):
            te = fold == f if cross else np.ones(n, bool); tr = np.flatnonzero(ok & ~te) if cross else np.flatnonzero(ok)
            inner = rng.permutation(np.arange(len(tr)) % 5).astype(np.int32)
            la[te] = (logit if binary else lasso)(W, y, tr, inner)[te]
            if k == 'g' and X.shape[1] > 100: fo[te] = np.nan; continue                    # plug-in with 200 predictors: lasso only
            fo[te] = forest(Xb, y, tr, np.flatnonzero(te), int(rng.integers(2**62)))
        out["lasso"][k], out["forest"][k] = la, fo
    return out

def clustered(psi, vil): s = np.bincount(vil, psi); J = len(s); return np.sqrt(s @ s * J / (J - 1)) / len(psi)

def plr(d, h):
    """Orthogonal estimate and standard error; then the plug-in estimate that uses g learned from Y - theta D, theta known."""
    v, u = d["D"] - h["m"], d["Y"] - h["mu"]; n = len(v); J = v @ v / n; th = (v @ u) / (v @ v); se = np.sqrt(np.mean((v * (u - th * v)) ** 2) / n) / J
    D, w = d["D"], d["Y"] - h["g"]; pi = (D @ w) / (D @ D); sp = np.sqrt(np.mean((D * (w - pi * D)) ** 2) / n) / (D @ D / n)
    return [th, se, pi, sp, np.sqrt(np.mean((h["m"] - d["m"]) ** 2)), np.sqrt(np.mean((h["mu"] - d["mu"]) ** 2))]

def ate(d, h, clip):
    D, Y, n = d["D"], d["Y"], len(d["Y"]); m = np.clip(h["m"], clip, 1 - clip); a = D / m - (1 - D) / (1 - m); g = np.where(D == 1, h["g1"], h["g0"])
    psi = h["g1"] - h["g0"] + a * (Y - g); th = psi.mean(); se = psi.std() / np.sqrt(n); q = h["g1"] - h["g0"]
    s2, nu2 = np.mean((Y - g) ** 2), 2 * np.mean(1 / m + 1 / (1 - m)) - np.mean(a ** 2)            # for the sensitivity bound
    r = [th, se, q.mean(), q.std() / np.sqrt(n), np.sqrt(np.mean((h["m"] - d["m"]) ** 2)),
         np.sqrt(np.mean((h["g1"] - d["g1"]) ** 2) + np.mean((h["g0"] - d["g0"]) ** 2)), np.sqrt(s2 * nu2) if nu2 > 0 else np.nan]
    r.append(clustered(psi - th, d["vil"]) if "vil" in d else np.nan); return r

def one(args):
    """Rows: scheme (0 without, 1 with cross-fitting, 2 whole villages) x learner x clip x columns."""
    c, r = args; t = time.time(); s = SET[c]; d = data(c, r); n = s["n"]; every = np.ones(n, bool); D, Y = d["D"], d["Y"]
    if s["m"] == "plr": T = dict(m=(D, every, False), mu=(Y, every, False), g=(np.ascontiguousarray(Y - d["th0"] * D), every, False))
    else: T = dict(m=(D, every, True), g1=(Y, D == 1, False), g0=(Y, D == 0, False))
    out = np.full((3, len(LEARN), 2, 8), np.nan)
    for a, (cross, fold) in enumerate([(False, d["fold"]), (True, d["fold"])] + ([(True, d["vfold"])] if "vfold" in d else [])):
        H = nuisance(d, fold, cross, 2 * 10**7 + 10**4 * c + r, T); H["true"] = d
        for b, l in enumerate(LEARN):
            if s["m"] == "plr": out[a, b, 0, :6] = plr(d, H[l])
            else:
                for k, clip in enumerate(CLIPS): out[a, b, k] = ate(d, H[l], clip)
    return r, out, time.time() - t

if __name__ == "__main__":
    from multiprocessing import Pool
    B, folder = int(sys.argv[1]), sys.argv[2]; os.makedirs(folder, exist_ok=True); todo = [int(x) for x in sys.argv[3:]] or [6, 1, 5, 8, 10, 11, 12, 2, 7, 9, 3, 4]
    with Pool(2) as pool:
        for c in todo:
            f = os.path.join(folder, f"set{c:02d}.npz")
            if os.path.exists(f) and np.load(f)["est"].shape[0] >= B: continue
            t = time.time(); est = np.empty((B, 3, len(LEARN), 2, 8)); used = 0.
            for r, o, s in pool.imap_unordered(one, [(c, r) for r in range(B)], chunksize=4): est[r] = o; used += s
            np.savez_compressed(f, est=est); print(f"setting {c:2d}: {B} replications, {time.time() - t:.1f} s elapsed, {used:.1f} processor-seconds", flush=True)
