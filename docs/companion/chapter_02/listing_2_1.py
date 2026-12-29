import numpy as np
import pandas as pd

d = pd.read_csv("ghana_hunger.csv")
y = d["hungry"].to_numpy()
x = np.log2(d["consumption"] / 43)         # 1 unit = consumption x 2
X = np.column_stack([np.ones(len(y)), x])

b = np.zeros(2)
for step in range(25):
    p = 1 / (1 + np.exp(-X @ b))
    score = X.T @ (y - p)
    info = X.T @ (X * (p * (1 - p))[:, None])
    move = np.linalg.solve(info, score)
    b += move
    if np.abs(move).max() < 1e-10:
        break

loglik = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
cov = np.linalg.inv(info)
u = X * (y - p)[:, None]                   # score of each household
g = pd.DataFrame(u).groupby(d["village"]).sum().to_numpy()
robust = np.sqrt(np.diag(cov @ (u.T @ u) @ cov))
village = np.sqrt(np.diag(cov @ (g.T @ g) @ cov))
print("steps", step + 1, " log-likelihood", round(loglik, 3))
print("estimate", b.round(4), " model", np.sqrt(np.diag(cov)).round(4))
print("robust  ", robust.round(4), " village", village.round(4))
