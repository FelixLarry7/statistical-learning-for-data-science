import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Lasso

v = pd.read_csv("ghana_villages.csv")
y = (v.log_consumption - v.log_consumption.mean()).to_numpy()
X = v.iloc[:, 2:]
name = list(X.columns)
X = ((X - X.mean()) / X.std(ddof=0)).to_numpy()
n, p, sigma = 154, 240, 0.27
lam = 0.8 * sigma * np.sqrt(2 * np.log(p) / 77)

def one_split(rng):                          # choose on a, infer on b
    i = rng.permutation(n)
    a, b = i[:77], i[77:]
    fit = Lasso(alpha=lam, fit_intercept=False).fit(X[a], y[a])
    S = np.flatnonzero(fit.coef_)
    G = np.linalg.inv(X[np.ix_(b, S)].T @ X[np.ix_(b, S)])
    z = G @ X[np.ix_(b, S)].T @ y[b] / (sigma * np.sqrt(np.diag(G)))
    return dict(zip(S, 2 * norm.sf(abs(z))))

rng = np.random.default_rng(1204)
runs = [one_split(rng) for _ in range(1000)]
for x in ("m_food", "s_farm", "m_nonfood"):
    j = name.index(x)
    q = np.array([r.get(j, 1.0) for r in runs])      # 1 if not chosen
    print(f"{x:10s} chosen {np.mean([j in r for r in runs]):.2f}  "
          f"p < 0.05 {np.mean(q < 0.05):.2f}  "
          f"twice the median {min(1, 2 * np.median(q)):.3f}")
