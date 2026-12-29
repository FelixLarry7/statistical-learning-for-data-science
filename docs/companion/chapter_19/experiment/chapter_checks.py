"""Numerical checks of the formulas and worked numbers in Chapter 19. Usage: python chapter_checks.py OUT.json [companion folder]
A passed check catches a misprint or a wrong constant. It does not prove a statement."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pilotB as pb
from graduation import robustness
C = {}; HERE = os.path.dirname(os.path.abspath(__file__))
def check(name, a, b, tol): C[name] = dict(value=float(a), expected=float(b), tolerance=tol, passed=bool(abs(a - b) <= tol)); print(("pass " if C[name]["passed"] else "FAIL ") + name, a, b)
x, w = np.polynomial.legendre.leggauss(48); x = (x + 1) / 2; w = w / 2; A, B, E3 = (z.ravel() for z in np.meshgrid(x, x, x, indexing="ij")); W = np.einsum("i,j,k->ijk", w, w, w).ravel(); M = lambda f: float(W @ f)
h, hw = np.polynomial.hermite_e.hermegauss(20); hw = hw / hw.sum()
# Theorem 19.1: mean score with errors put in, averaged over X, V and zeta
th = .5; m = np.sin(np.pi * A) + B; g = np.cos(np.pi * A) + B**2 + E3; mu = th * m + g; dm = .3 * np.cos(3 * A) - .1 * B; du = .2 * A * E3 - .4
def mean_po(t):
    s = 0
    for v, a in zip(h, hw):
        for z, b in zip(h, hw):
            D = m + v; Y = th * D + g + z; r = D - m - t * dm; s += a * b * M(r * (Y - mu - t * du - th * r))
    return s
for t in (1., -.7, .1): check(f"Theorem 19.1, t={t}", mean_po(t), t * t * M(dm * (du - th * dm)), 1e-12)
check("Theorem 19.1, derivative", (mean_po(1e-3) - mean_po(-1e-3)) / 2e-3, 0, 1e-10)
check("plug-in score, derivative", sum(a * M((m + v) * (-(du))) for v, a in zip(h, hw)), -M(m * du), 1e-12)
# Problem 19.18: score with g in place of mu
def mean_g(t):
    s = 0
    for v, a in zip(h, hw):
        for z, b in zip(h, hw): D = m + v; Y = th * D + g + z; s += a * b * M((D - m - t * dm) * (Y - th * D - g - t * du))
    return s
check("Problem 19.18, derivative", (mean_g(1e-3) - mean_g(-1e-3)) / 2e-3, 0, 1e-10)
# Proposition 19.2
p = pb.expit(1.5 * (A - .5) + B - .5); g0 = 2 * A + B**2; g1 = g0 + 1 + E3; ph = np.clip(p + .1 * np.sin(5 * A) - .05 * B, .05, .95); h1 = g1 + .3 * A - .1; h0 = g0 - .2 * E3
lhs = M(h1 - h0 + p * (g1 - h1) / ph - (1 - p) * (g0 - h0) / (1 - ph)) - 1.5; check("Proposition 19.2", lhs, M((ph - p) * ((h1 - g1) / ph + (h0 - g0) / (1 - ph))), 1e-13)
check("average effect", M(g1 - g0), 1.5, 1e-13); check("overlap, lowest", pb.expit(-1.25), .22, .005); check("overlap, highest", pb.expit(1.25), .78, .005); check("weak overlap, lowest", pb.expit(-np.log(49)), .02, 1e-12); check("3.89 is log 49", np.log(49), 3.89, .005)
# Proposition 19.3 and the invariance used in Section 19.4.2 and Problem 19.21
gap = 0; d = pb.data(1, 7); X = d["X"]; Q = ((X[:, None] - X[None]) ** 2).sum(-1); np.fill_diagonal(Q, np.inf); order = np.argsort(Q, 1)
for i, k in enumerate(pb.KS):
    o = pb.knn(X, np.column_stack([d["Y"], d["D"]]), np.ones(500, bool), d["fold"], False)[i]; L = np.column_stack([d["Y"], d["D"]])[order[:, :k - 1]].mean(1)
    a = pb.plr(d, dict(m=o[:, 1], mu=o[:, 0], g=o[:, 0])); b = pb.plr(d, dict(m=L[:, 1], mu=L[:, 0], g=L[:, 0])); gap = max(gap, abs(a[0] - b[0]), abs(a[1] - b[1]), np.abs(d["Y"] - o[:, 0] - (1 - 1 / k) * (d["Y"] - L[:, 0])).max())
check("Proposition 19.3 and invariance, largest gap", gap, 0, 1e-12)
# weighted effect, equation (19.4), and Problem 19.15
sd = .5 + A; check("weighted effect, numerator", M(sd**2 * A), .7083, 5e-5); check("weighted effect, denominator", M(sd**2), 1.0833, 5e-5); check("weighted effect", M(sd**2 * A) / M(sd**2), .654, 5e-4)
check("Problem 19.15, average", M(1 + A), 1.5, 1e-12); check("Problem 19.15, weighted", M(A * (1 + A)) / M(A), 5 / 3, 1e-12)
# plug-in limit (19.6) and Figure 19.2 by simulation of the many-predictor design
rng = np.random.default_rng(1902); n = 4_000_000; f = np.sqrt(1.25) * rng.standard_normal(n); D = f + rng.standard_normal(n); Y = .5 * D + f + rng.standard_normal(n)
check("dense coefficient", np.sqrt(1.25 / 200), .079, 5e-4); check("Figure 19.2, plug-in at 10%", np.mean(D * (Y - .5 * D - .9 * f)), .125, .004); r = D - .9 * f; check("Figure 19.2, orthogonal at 10%", np.mean(r * (Y - .9 * 1.5 * f - .5 * r)), .0125, .003)
check("setting 4, learner that learns nothing", (D @ Y) / (D @ D), 1.056, .002); check("setting 4, formula", .5 + 1.25 / 2.25, 1.056, 5e-4)
# Theorem 19.4, variance: here E[V^2 zeta^2]/(E V^2)^2 = 1
check("Theorem 19.4, standard error at n=500", 1 / np.sqrt(500), .0447, 5e-5); check("n^(-1/4) at 2,000", 2000 ** -.25, .15, .005); check("standard error at n=2,000", 1 / np.sqrt(2000), .022, 5e-4)
check("efficiency bound, settings 6 and 7", M(1 / p + 1 / (1 - p)) + 1 / 12, 4.3687, 5e-5)
# Proposition 19.5: identity and bound
T = json.load(open(os.path.join(HERE, "hidden_truth.json")))
for c, a in ((10, .5), (11, 1.)):
    lin = 1.5 * (A - .5) + B - .5; u, wu = np.polynomial.hermite_e.hermegauss(60); wu = wu / wu.sum(); ml = pb.expit(lin[:, None] + a * u); ms = ml @ wu; u1 = (ml * u) @ wu / ms; u0 = -(ml * u) @ wu / (1 - ms)
    e = ((ml * (u1[:, None] - u) * (1 / ms[:, None] - 1 / ml) - (1 - ml) * (u0[:, None] - u) * (1 / (1 - ms[:, None]) - 1 / (1 - ml))) @ wu) * a
    bias = a * M(u1 - u0); check(f"Proposition 19.5 identity, setting {c}", -M(e), bias, 1e-9); check(f"hidden-confounder bias, setting {c}", bias, T[str(c)]["bias"], 1e-6); check(f"bound is not smaller than bias, setting {c}", float(T[str(c)]["bound"] >= bias), 1, 0)
for q in (.3, 1.7): r = robustness(q, 2.); check(f"robustness value solves its equation, {q}", 2 * r / np.sqrt(1 - r), q, 1e-12)
# problems
check("Problem 19.19a", .05 * (.2 / .55 + .2 / .45), .0404, 5e-5); check("Problem 19.19b", .05 * (.2 / .15 + .2 / .85), .0784, 5e-5)
b1, b0 = g1 * 0 + 2., g0 * 0 + 1.; rr = p * (1 - p) * ((g1 - b1) / p + (g0 - b0) / (1 - p)) ** 2; v = M(1 / p + 1 / (1 - p)) + 1 / 12 + M(rr); N = 2_000_000; Z = rng.uniform(size=(N, 3)); q = pb.expit(1.5 * (Z[:, 0] - .5) + Z[:, 1] - .5); D = rng.uniform(size=N) < q; Y = 2 * Z[:, 0] + Z[:, 1] ** 2 + D * (1 + Z[:, 2]) + rng.standard_normal(N)
phi = 2. - 1. + D * (Y - 2.) / q - (1 - D) * (Y - 1.) / (1 - q); check("Problem 19.20a, mean", phi.mean(), 1.5, .01); check("Problem 19.20b, variance over formula", phi.var() / v, 1, .01)
e, s = np.array([.30, .35, .33]), np.array([.060, .055, .058]); md = np.median(e); check("Problem 19.23, median", md, .33, 1e-12); check("Problem 19.23, standard error", np.sqrt(np.median(s**2 + (e - md) ** 2)), .0585, 5e-5)
check("Problem 19.25a", robustness(.5, 2.), .2207, 5e-5); check("Problem 19.25b, half-width", 2 * np.sqrt(.1 * .05 / .95), .1451, 5e-5)
# printed listing results
if len(sys.argv) > 2:
    o = json.load(open(os.path.join(sys.argv[2], "outputs", "python_listings.json"))); check("Listing 19.1, estimate", o["theta"], 1.414, 5e-4); check("Listing 19.1, standard error", o["se"], .098, 5e-4)
    check("Listing 19.1, lower limit", o["theta"] - pb.Z * o["se"], 1.222, 5e-4); check("Listing 19.1, upper limit", o["theta"] + pb.Z * o["se"], 1.606, 5e-4); check("Listing 19.2, gap", o["gap"], 0, 1e-15)
    for k, z in (("2 neighbours, without", 81.0), ("2 neighbours, with", 97.3), ("15 neighbours, without", 94.3), ("15 neighbours, with", 94.3)): check("Listing 19.4, " + k, o["coverage"][k], z, .05)
    # numbers quoted from the experiment and from the Ghana analysis
    import pandas as pd; from decimal import Decimal, ROUND_HALF_UP
    ru = lambda v, k: float(Decimal(repr(round(float(v), 8))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP)); O = os.path.join(sys.argv[2], "outputs")
    A_ = pd.read_csv(os.path.join(O, "pilotB_summary.csv")); A_ = A_[A_.propensity_limit.isna() | (A_.propensity_limit == .05)]; K = A_.set_index(["setting", "learner", "cross_fitting"]); q = lambda c, l, s, f="coverage": K.loc[(c, l, s), f]
    for nm, v, z in (("forest, setting 6, without", q(6, "forest", "without"), 81.2), ("forest, setting 6, with", q(6, "forest", "with"), 96.3), ("forest, setting 8, without", q(8, "forest", "without"), 44.6), ("forest, setting 8, with", q(8, "forest", "with"), 93.1),
                     ("lasso, setting 4, without", q(4, "lasso", "without"), 82.4), ("lasso, setting 4, with", q(4, "lasso", "with"), 46.7), ("lasso, setting 3, orthogonal", q(3, "lasso", "with"), 92.4), ("lasso, setting 3, plug-in", q(3, "lasso", "with", "plugin_coverage"), 2.6),
                     ("2 neighbours, setting 1", q(1, "nn2", "with"), 85.9), ("2 neighbours, setting 2", q(2, "nn2", "with"), 86.6), ("truth known, setting 5", q(5, "true", "with"), 11.2), ("truth known, setting 10", q(10, "true", "with"), 36.2), ("truth known, setting 11", q(11, "true", "with"), 0.),
                     ("truth known, setting 12", q(12, "true", "with"), 85.5), ("setting 12, village standard error", q(12, "true", "with", "coverage_village_se"), 93.8), ("50 neighbours, setting 8", q(8, "nn50", "with"), 75.2), ("50 neighbours, setting 6", q(6, "nn50", "with"), 95.6)): check("quoted coverage: " + nm, ru(v, 1), z, 1e-9)
    check("quoted bias: lasso, setting 3", ru(q(3, "lasso", "with", "bias"), 2), .02, 1e-9); check("quoted bias: plug-in, setting 3", ru(q(3, "lasso", "with", "plugin_bias"), 2), .10, 1e-9); check("quoted bias: lasso, setting 4", ru(q(4, "lasso", "with", "bias"), 2), .09, 1e-9); check("setting 5 settles on 0.654", ru(.5 + q(5, "true", "with", "bias"), 3), .654, 1e-9)
    ro = pd.read_csv(os.path.join(O, "readoff_setting3.csv")).iloc[0]; check("quoted bias: one lasso", ru(ro.bias, 2), .17, 1e-9); check("quoted coverage: one lasso", ru(ro.coverage, 1), 2.0, 1e-9)
    H_ = A_[A_.setting.isin([1, 2, 6, 7]) & (A_.cross_fitting == "with") & A_.learner.isin(["nn15", "nn50", "lasso", "forest"])].coverage; check("assumptions hold, lowest", ru(H_.min(), 1), 93.3, 1e-9); check("assumptions hold, highest", ru(H_.max(), 1), 96.6, 1e-9)
    mv = max(abs(q(c, l, "with") - q(c, l, "without")) for c in (1, 2) for l in ("nn2", "nn15", "nn50", "lasso", "forest")); check("settings 1 and 2, cross-fitting moves coverage by under 3 points", float(mv < 3), 1, 0); check("interval length ratio, setting 6, 2 neighbours", q(6, "nn2", "with", "mean_length") / q(6, "nn2", "without", "mean_length"), 7.8, .05)
    f = A_[A_.setting.isin([1, 2, 3, 4, 6, 7]) & (A_.cross_fitting == "with") & (A_.learner != "true")].copy(); f["p"] = np.sqrt(f.n) * f.error_treatment * np.where(f.setting <= 5, f.error_outcome + .5 * f.error_treatment, f.error_outcome); a = f[f.p < 2.5].coverage; b = f[(f.p >= 2.5) & (f.p < 6)].coverage
    for nm, v, z in (("product below 2.5, lowest", a.min(), 94.5), ("product below 2.5, highest", a.max(), 96.6), ("product 2.5 to 6, lowest", b.min(), 92.4), ("product 2.5 to 6, highest", b.max(), 94.1)): check(nm, ru(v, 1), z, 1e-9)
    ls = json.load(open(os.path.join(O, "least_squares_check.json"))); check("least squares, setting 4", ru(ls["4"]["coverage"], 1), 95.4, 1e-9); se = pd.read_csv(os.path.join(O, "pilotB_sensitivity.csv")).set_index(["setting", "learner"])
    check("robustness value, setting 10", ru(se.loc[(10, "lasso"), "rv"], 2), .52, 1e-9); check("robustness value, setting 11", ru(se.loc[(11, "lasso"), "rv"], 2), .56, 1e-9); check("widened intervals, setting 10", float(se.loc[(10, "lasso"), "covered"] >= 98.8), 1, 0); check("widened intervals, setting 11", float(se.loc[(11, "lasso"), "covered"] >= 98.8), 1, 0)
    for c, z in (("10", (.19, .07, .24, .28)), ("11", (.46, .27, .83, 1.15))):
        for k, v in zip(("cf_y", "cf_d", "bias", "bound"), z): check(f"setting {c}, {k}", ru(T[c][k], 2), v, 1e-9)
    G = json.load(open(os.path.join(O, "graduation.json"))); a = G["asset_index_fup"]; bm = json.load(open(os.path.join(O, "graduation_benchmark.json")))
    for nm, v, z in (("Ghana, regression", a["ols"], .350), ("Ghana, learned", a["learned"], .313), ("Ghana, known", a["known"], .328), ("Ghana, robustness value", a["known_rv"], .148), ("Ghana, robustness value for the limit", a["known_rva"], .104), ("Ghana, benchmark strength", bm["R2_Y"], .141), ("Ghana, estimate without assets", bm["known"], .374), ("Ghana, difference from learned propensity", a["known"] - a["learned"], .015)): check(nm, ru(v, 3), z, 1e-9)
    z = [G["index_foodsecurity" + w] for w in ("_end", "_fup")]; check("Ghana, every food security interval includes zero", float(all(abs(g_[k]) < 1.96 * g_[k + "_vse"] for g_ in z for k in ("ols", "learned", "known"))), 1, 0)
    R = pd.read_csv(os.path.join(O, "R_replication.csv")); g_ = [(100 * r.covered - q(int(r.setting), f"nn{int(r.neighbours)}", "with" if r.crossfit else "without"), np.hypot(100 * np.sqrt(r.covered * (1 - r.covered) / r.reps), q(int(r.setting), f"nn{int(r.neighbours)}", "with" if r.crossfit else "without", "coverage_mcse"))) for r in R.itertuples()]
    check("R replication, largest gap in points", ru(max(abs(x) for x, _ in g_), 1), 2.3, 1e-9); check("R replication, largest gap in standard errors", ru(max(abs(x) / y for x, y in g_), 1), 1.9, 1e-9)
print(sum(c["passed"] for c in C.values()), "of", len(C), "checks passed"); json.dump(C, open(sys.argv[1], "w"), indent=1); sys.exit(0 if all(c["passed"] for c in C.values()) else 1)
