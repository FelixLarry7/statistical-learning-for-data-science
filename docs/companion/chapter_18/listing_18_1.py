import numpy as np
import pandas as pd

s = pd.read_csv("constructed_study.csv")
D, Y, n = s.treated.to_numpy(float), s.y.to_numpy(), len(s)
country = pd.get_dummies(s.country).to_numpy(float)
X = np.column_stack([country, s.loc[:, "assets":]])

def logistic_fit(X, D, steps=25):                 # Newton's method
    b = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ b))
        W = X * (p * (1 - p))[:, None]
        b += np.linalg.solve(W.T @ X, X.T @ (D - p))
    return 1 / (1 + np.exp(-X @ b))

m = logistic_fit(X, D)                            # propensity score
Z = np.column_stack([X, s.assets**2])             # outcome regressions
g1, g0 = (Z @ np.linalg.lstsq(Z[D == d], Y[D == d], rcond=None)[0]
          for d in (1, 0))
w1, w0 = D / m, (1 - D) / (1 - m)
phi = g1 - g0 + w1 * (Y - g1) - w0 * (Y - g0)     # one value per household

print(f"raw difference     {Y[D == 1].mean() - Y[D == 0].mean():.4f}")
print(f"outcome regression {np.mean(g1 - g0):.4f}")
print(f"weighting          {w1 @ Y / w1.sum() - w0 @ Y / w0.sum():.4f}")
print(f"augmented          {phi.mean():.4f}")
print(f"standard error     {phi.std(ddof=1) / np.sqrt(n):.4f}")
