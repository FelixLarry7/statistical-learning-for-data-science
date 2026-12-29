"""Table 19.6: our own Python code against DoubleML for R on the same folds. Run run_listings.R first. Usage: python compare_with_R.py"""
import os, numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Lasso
H = os.path.dirname(os.path.abspath(__file__)); R = pd.read_csv(os.path.join(H, "outputs", "r_estimates.csv")); ns = {}
exec(open(os.path.join(H, "listings", "listing_19_1.py")).read(), ns)
def read(f): s = pd.read_csv(os.path.join(H, "data", f)); x = s[["x1", "x2", "x3"]].to_numpy(); return np.column_stack([x, x**2]), s.d.to_numpy(), s.y.to_numpy(), s.fold.to_numpy()
def partial(X, D, Y, fold, learner):
    v, u = np.empty(len(Y)), np.empty(len(Y))
    for k in np.unique(fold): t, a = fold == k, fold != k; v[t] = D[t] - learner().fit(X[a], D[a]).predict(X[t]); u[t] = Y[t] - learner().fit(X[a], Y[a]).predict(X[t])
    th = v @ u / (v @ v); return th, np.sqrt(np.mean((v * (u - th * v)) ** 2) / len(v)) / np.mean(v**2)
logistic = lambda: LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-12, max_iter=1000)
S = read("ch19_sample.csv"); P = read("ch19_sample_plr.csv")
ours = [ns["average_effect"](*S, LinearRegression, logistic)[:2], partial(*P, LinearRegression), partial(*P, lambda: Lasso(alpha=.05, tol=1e-14, max_iter=10**6))]
R["gap_estimate"] = [abs(a[0] - b) for a, b in zip(ours, R.estimate)]; R["gap_se"] = [abs(a[1] - b) for a, b in zip(ours, R.se)]
R.to_csv(os.path.join(H, "outputs", "python_r_gaps.csv"), index=False); print(R.to_string())
