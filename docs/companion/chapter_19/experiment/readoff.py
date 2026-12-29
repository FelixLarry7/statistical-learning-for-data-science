"""Addition 5 of the run plan: the treatment coefficient read off one lasso of Y on D and X, with D unpenalised. Usage: python readoff.py REPS OUT.npz"""
import os, sys, numpy as np, ctypes as ct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pilotB as pb
def one(r):
    d = pb.data(3, r); X, D, Y = d["X"], d["D"], d["Y"]; n = len(Y); D0 = D - D.mean(); Y0 = Y - Y.mean(); X0 = X - X.mean(0)
    p = lambda A: A - np.outer(D0, D0 @ A) / (D0 @ D0) if A.ndim == 2 else A - D0 * (D0 @ A) / (D0 @ D0)      # sweep D out, so that it carries no penalty
    A = p(X0); sd = A.std(0); A = np.asfortranarray(A / sd); y = p(Y0); q = 30; top = np.abs(A.T @ y).max() / n; L = top * np.geomspace(1, .02, q); e = np.zeros(q)
    inner = np.random.default_rng([3, r, 9]).permutation(np.arange(n) % 5).astype(np.int32); one_ = ct.c_double(1.)
    if pb.lib.cv(pb.P(A), pb.P(y), n, 200, pb.P(inner), 5, pb.P(L), q, one_, ct.c_double(1e-4), 100000, pb.P(e)) < 0: raise RuntimeError
    k = int(e.argmin()); B = np.zeros((k + 1, 200))
    if pb.lib.path(pb.P(A), pb.P(y), n, 200, pb.P(L), k + 1, one_, ct.c_double(1e-7), 100000, -1, pb.P(B), None, None, 0, None) < 0: raise RuntimeError
    g = X0 @ (B[-1] / sd); w = Y0 - g; t = (D0 @ w) / (D0 @ D0); se = np.sqrt(np.mean((D0 * (w - t * D0)) ** 2) / n) / np.mean(D0 ** 2)
    return t, se, np.sqrt(np.mean((g - d["g"]) ** 2))
if __name__ == "__main__":
    o = np.array([one(r) for r in range(int(sys.argv[1]))]); np.savez_compressed(sys.argv[2], est=o); t, s = o[:, 0], o[:, 1]
    print("bias %.4f (%.4f) spread %.4f mean se %.4f coverage %.2f error of g %.3f" % (t.mean() - .5, t.std(ddof=1) / len(t) ** .5, t.std(ddof=1), s.mean(), 100 * np.mean(abs(t - .5) <= pb.Z * s), o[:, 2].mean()))
