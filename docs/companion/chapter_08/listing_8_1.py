import numpy as np
import pandas as pd

d = pd.read_csv("ghana_linear.csv").iloc[:1500]
x = np.log2(d["consumption"] / 43).to_numpy()
y = d["security"].to_numpy() - d["security"].mean()
new = np.array([-1.5, 0.0, 1.5])
n, lam = len(x), 0.01

def features(u):                      # of the kernel (1 + u v)^2
    return np.column_stack([np.ones(len(u)), 2**0.5 * u, u**2])

F = features(x)                                  # 3 unknowns
b = np.linalg.solve(F.T @ F + n * lam * np.eye(3), F.T @ y)
print("features:", (features(new) @ b).round(6))

K = (1 + np.outer(x, x)) ** 2                    # n unknowns
a = np.linalg.solve(K + n * lam * np.eye(n), y)
print("kernel  :", ((1 + np.outer(new, x)) ** 2 @ a).round(6))

gauss = lambda u, v: np.exp(-(u[:, None] - v[None]) ** 2 / 2)
G = gauss(x, x)                          # no finite feature list
c = np.linalg.solve(G + n * lam * np.eye(n), y)
print("Gaussian:", (gauss(new, x) @ c).round(6), " df",
      np.trace(np.linalg.solve(G + n * lam * np.eye(n), G)).round(1))
