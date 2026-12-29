import numpy as np
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(2210)
n = 4000

def sample(rho):                              # only x1 and x3 matter
    z = rng.normal(size=(n, 4))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    return z, z[:, 0] + z[:, 2] + rng.normal(size=n)

def forest(X, y):
    return RandomForestRegressor(200, min_samples_leaf=5, max_features=2,
                                 random_state=0).fit(X, y)

def mse(fit, X, y):
    return np.mean((y - fit.predict(X)) ** 2)

print("correlation  score      x1     x2     x3     x4")
for rho in (0.0, 0.8, 0.95):
    (X, y), (V, u) = sample(rho), sample(rho)          # training, test
    full = forest(X, y)
    base = mse(full, V, u)
    shuffled, refitted = [], []
    for j in range(4):
        P = V.copy()
        P[:, j] = rng.permutation(P[:, j])
        shuffled.append(mse(full, P, u) - base)
        rest = [k for k in range(4) if k != j]
        refitted.append(mse(forest(X[:, rest], y), V[:, rest], u) - base)
    for name, score in (("shuffle", shuffled), ("refit", refitted)):
        print(f"{rho:11.2f}  {name:8s}", *(f"{s:6.2f}" for s in score))
