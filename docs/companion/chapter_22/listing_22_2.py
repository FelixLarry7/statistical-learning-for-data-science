import numpy as np
import pandas as pd

s = pd.read_csv("households.csv")
country = pd.get_dummies(s.country, drop_first=True).to_numpy(float)
X = np.column_stack([np.ones(len(s)), country, s.loc[:, "consumption":]])
poor = (s.spend < 60).to_numpy(float)
order = np.random.default_rng(2211).permutation(len(s))
a, b = order[:4709], order[4709:]                      # fit, decide

w = np.zeros(X.shape[1])                               # logistic regression
for _ in range(30):
    p = 1 / (1 + np.exp(-X[a] @ w))
    H = (X[a] * (p * (1 - p))[:, None]).T @ X[a]
    w += np.linalg.solve(H, X[a].T @ (poor[a] - p))
p, y = 1 / (1 + np.exp(-X[b] @ w)), poor[b]

def cost(threshold, miss):                          # per 1,000 households
    serve = p >= threshold
    return 1000 * np.mean(miss * y * ~serve + (1 - y) * serve)

grid = np.linspace(0, 1, 201)
print("miss costs  threshold  served  cost  best by search  at one half")
for miss in (1, 3, 9):
    t = 1 / (1 + miss)                                 # from costs alone
    best = grid[np.argmin([cost(g, miss) for g in grid])]
    share = np.mean(p >= t)
    print(f"{miss:10d} {t:10.2f} {share:7.2f} {cost(t, miss):5.0f}"
          f" {best:9.2f} ({cost(best, miss):.0f}) {cost(0.5, miss):11.0f}")
