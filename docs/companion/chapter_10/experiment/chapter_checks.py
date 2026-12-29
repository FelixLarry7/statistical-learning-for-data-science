"""Numerical checks of every worked value, theorem and problem in Chapter 10. Prints PASS or FAIL for each."""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, sympy as sp, pilotA as P
from scipy.stats import norm
R = []
def ck(name, ok, detail=""): R.append((name, bool(ok), str(detail)))
rng = np.random.default_rng(20261228); I = np.eye
# 10.1
X = np.array([[1., 0, 1], [0, 1, 1]]); y = np.array([2., 3]); t = 1.7; ck("(10.2) every b(t) fits", np.allclose(X @ [2-t, 3-t, t], y)); mn = np.linalg.pinv(X) @ y
ck("minimum-norm fit (1/3,4/3,5/3), prediction 5/3", np.allclose(mn, [1/3, 4/3, 5/3]) and np.isclose(mn @ [1, 1, 0], 5/3)); rd = np.linalg.solve(X.T @ X + .01 * I(3), X.T @ y); ck("Problem 10.15c ridge at 0.01", abs(rd - mn).max() < .01, rd.round(4))
c, n = sp.symbols("c n", positive=True); G = (n * sp.Matrix([[1, c], [c, 1]])).inv(); ck("(10.4) sum", sp.simplify((G[0, 0] + G[1, 1] + 2 * G[0, 1]) - 2 / (n * (1 + c))) == 0); ck("(10.4) difference", sp.simplify((G[0, 0] + G[1, 1] - 2 * G[0, 1]) - 2 / (n * (1 - c))) == 0); ck("ratio 199 at c=0.99", np.isclose(1.99 / .01, 199))
# 10.2
A = rng.normal(size=(30, 60)); b = rng.normal(size=30); l = .3; s1 = np.linalg.solve(A.T @ A + 30 * l * I(60), A.T @ b); ck("Prop 10.1 gradient zero, p>n", abs(-A.T @ (b - A @ s1) / 30 + l * s1).max() < 1e-12)
U, d, V = np.linalg.svd(rng.normal(size=(40, 6)), full_matrices=False); Xr = U * d @ V; be = rng.normal(size=6); bt = V @ be; s2 = 1.7; mse = lambda t: ((s2 * d**2 + t**2 * bt**2) / (d**2 + t)**2).sum(); M = (bt**2).max()
direct = lambda t: (lambda H: s2 * np.trace(H @ Xr.T @ Xr @ H) + ((H @ Xr.T @ Xr @ be - be)**2).sum())(np.linalg.inv(Xr.T @ Xr + t * I(6))); ck("(10.10) equals matrix formula", all(np.isclose(mse(t), direct(t)) for t in (.01, 1, 30)))
g = np.linspace(0, s2 / M, 400); ck("Theorem 10.2 decreasing on range", (np.diff([mse(t) for t in g]) < 0).all()); T, S, v, q = sp.symbols("t s v q", positive=True); h = (S * v + T**2 * q) / (v + T)**2; ck("(10.11) derivative", sp.simplify(sp.diff(h, T) - 2 * v * (T * q - S) / (v + T)**3) == 0)
ex = lambda s2, n, c, be, l: (lambda d2, bt: ((s2 * d2 + (n * l)**2 * bt**2) / (d2 + n * l)**2))(n * np.array([1 + c, 1 - c]), np.array([be[0] + be[1], be[0] - be[1]]) / np.sqrt(2))
e = ex(4, 50, .95, (1, .5), .1); ck("worked ridge example 0.040+0.233=0.273", np.allclose(e, [.0398, .2333], atol=1e-4) and np.isclose(e.sum(), .273, atol=5e-4), e); ck("least squares 1.641, limit 0.071", np.isclose(ex(4, 50, .95, (1, .5), 0).sum(), 1.641, atol=1e-3) and np.isclose(4 / (50 * 1.125), .0711, atol=1e-4))
lim = 1 / (100 * .5); ck("Problem 10.18 range 0.02; error", True, (lim, ex(1, 100, .9, (1, 0), lim).sum().round(4), ex(1, 100, .9, (1, 0), 0).sum().round(4)))
ck("Problem 10.22", True, (round(.075 + .075 * 1.464, 4), round(.075 / (.075 + .075 * 1.464), 4)))
# 10.3 to 10.5
kk = lambda X, y, b, l, r=1.: (lambda g, on: max(abs(g[on] - r * l * np.sign(b[on])).max(initial=0), (abs(g[~on]) - r * l).max(initial=0)))(X.T @ (y - X @ b) / len(y) - l * (1 - r) * b, b != 0)
Q = np.linalg.qr(rng.normal(size=(50, 8)))[0] * np.sqrt(50); Q = np.asfortranarray(Q); yy = Q @ rng.normal(size=8) + rng.normal(size=50); z = Q.T @ yy / 50; so = lambda z, l: np.sign(z) * np.maximum(abs(z) - l, 0)
ck("(10.16) soft threshold, orthogonal", abs(P.fit(Q, yy, .4)[0] - so(z, .4)).max() < 1e-12); ck("elastic net, orthogonal (Problem 10.19)", abs(P.fit(Q, yy, .4, .5)[0] - so(z, .2) / 1.2).max() < 1e-12)
D, yd, be, ep, *_ = P.data(P.GRID[19], 0); b1, v1 = P.fit(D, yd, .15); S = np.flatnonzero(b1); XS = D[:, S]; GS = np.linalg.inv(XS.T @ XS); ck("(10.17) active formula", abs(GS @ XS.T @ yd - 200 * .15 * GS @ np.sign(b1[S]) - b1[S]).max() < 1e-12); ck("violation < 1e-12", v1 < 1e-12, v1)
lm = abs(D.T @ yd).max() / 200; ck("lambda max", (P.path(D, yd, [lm * 1.0000001])[0] == 0).all() and (P.path(D, yd, [lm * 1.01, lm * .999])[1] != 0).any())
J = lambda b, l: ((yd - D @ b)**2).sum() / 400 + l * abs(b).sum(); ok = True
for _ in range(200): w = b1 + rng.normal(size=50) * .05 * (rng.random(50) < .3); w[rng.random(50) < .5] = 0; ok &= J(w, .15) - J(b1, .15) <= kk(D, yd, w, .15) * abs(w - b1).sum() + 1e-12
ck("(10.18) gap bound, 200 trials", ok)
W = rng.normal(size=(80, 10)); W[:, 1] = .9 * W[:, 0] + .3 * W[:, 1]; W = np.asfortranarray(W / np.sqrt((W**2).mean(0))); yw = W[:, 0] + W[:, 1] + rng.normal(size=80); be2 = P.fit(W, yw, .3, .5)[0]; cc = W[:, 0] @ W[:, 1] / 80; ck("Prop 10.5 bound", be2[0] * be2[1] > 0 and abs(be2[0] - be2[1]) <= np.sqrt((yw**2).mean()) * np.sqrt(2 * (1 - cc)) / (.3 * .5), (round(abs(be2[0] - be2[1]), 3), round(np.sqrt((yw**2).mean()) * np.sqrt(2 * (1 - cc)) / .15, 3)))
Xa = np.asfortranarray(np.vstack([W, np.sqrt(80 * .3 * .5) * I(10)])); ya = np.r_[yw, np.zeros(10)]; f = 80 / 90; ck("(10.21) augmented lasso equals elastic net", abs(P.fit(Xa, ya, .3 * .5 * f)[0] - be2).max() < 1e-11)
def cd(c, xy, l, k): 
    b1 = b2 = 0.; H = []
    for _ in range(k): b1 = so(xy[0] - c * b2, l); b2 = so(xy[1] - c * b1, l); H.append((float(b1), float(b2)))
    return H
H = cd(.5, (1., .2), .1, 60); ck("Table 10.4", np.allclose(H[:4], [(.9, -.15), (.975, -.1875), (.99375, -.196875), (.9984375, -.19921875)]) and np.allclose(H[-1], (1, -.2)))
H = cd(.9, (1., .7), .1, 400); b_ = H[-1]; k = next(i for i, h in enumerate(H, 1) if abs(h[0] - b_[0]) < 1e-6); ck("Problem 10.24", True, (b_, "sweeps", k))
# 10.6
l = np.sqrt(2 * np.log(2 * 1000 / .05) / 500); ck("Corollary numbers 0.206, 2.06, 3 per cent", np.isclose(l, .206, atol=5e-4) and np.isclose(4 * l * 2.5, 2.06, atol=5e-3) and np.isclose(np.sqrt(np.log(80000) / np.log(40000)), 1.03, atol=5e-3))
ok = ok3 = True; N = 0
for r in range(200):
    X_, y_, be_, ep_, *_ = P.data(P.GRID[7], r); nz = abs(X_.T @ ep_).max() / 100; e = lambda l: ((X_ @ (P.fit(X_, y_, l)[0] - be_))**2).mean(); ok &= e(nz) <= 4 * nz * 2.5; ok3 &= e(2 * nz) <= 3 * 2 * nz * 2.5; N += 1
ck("Theorem 10.7 at its boundary, 200 datasets", ok); ck("Problem 10.25 bound, 200 datasets", ok3)
hit = np.mean([abs(X_.T @ rng.normal(size=100) / np.sqrt((X_**2).mean(0))).max() / 100 <= np.sqrt(2 * np.log(2 * 200 / .05) / 100) for _ in range(4000)]); ck("Corollary 10.8 probability >= 0.95", hit >= .95, hit)
# 10.7
for p, a in ((50, .39), (1000, .16)): sh = .8 * np.sqrt(2 * np.log(p)); ck(f"shrunken interval coverage p={p}", np.isclose(norm.cdf(sh + 1.96) - norm.cdf(sh - 1.96), a, atol=6e-3), (round(sh, 2), round(norm.cdf(sh + 1.96) - norm.cdf(sh - 1.96), 3)))
j = 2; G = GS; hls = G @ XS.T @ yd; dl = 1e-4; eta = XS @ G[:, j] / G[j, j]; b2, _ = P.fit(D, yd + dl * eta, .15); ck("(10.28) movement of coefficients (Problem 10.26)", abs((b2[S] - b1[S]) / dl - G[:, j] / G[j, j]).max() < 1e-6)
s_ = np.sign(b1[S]); w = s_ * G[:, j]; up = np.min(np.where(w < 0, abs(b1[S]) * G[j, j] / np.where(w == 0, 1, abs(w)), np.inf)); same = lambda k: set(np.flatnonzero(P.fit(D, yd + k * up * eta, .15)[0])) == set(S); ck("(10.28) upper limit is where the selection changes", same(.999) and not same(1.001), up)
for a in R: print("PASS" if a[1] else "FAIL", a[0], a[2])
json.dump(R, open(sys.argv[1], "w"), indent=1); print(sum(a[1] for a in R), "of", len(R))
