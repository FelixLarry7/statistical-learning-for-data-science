import numpy as np
import pandas as pd

d = pd.read_csv("ghana_rules.csv")
X = d.drop(columns=["village", "hungry"]).to_numpy()
X = (X - X.mean(axis=0)) / X.std(axis=0)
y = d["hungry"].to_numpy(float)
rng = np.random.default_rng(610)
order = rng.permutation(len(y))
fit, new, spare = order[:1000], order[1000:2000], order[2000:]

def ridge(A, b, Q, lam=1.0):
    m, c = A.mean(axis=0), b.mean()
    G = (A - m).T @ (A - m) / len(b) + lam * np.eye(A.shape[1])
    return c + (Q - m) @ np.linalg.solve(G, (A - m).T @ (b - c) / len(b))

def nearest(A, b, Q):
    dist = (Q**2).sum(1)[:, None] - 2 * Q @ A.T + (A**2).sum(1)
    return b[dist.argmin(axis=1)]

for name, rule in (("ridge", ridge), ("nearest", nearest)):
    loss = lambda A, b, cases: (y[cases] - rule(A, b, X[cases])) ** 2
    on_fit, on_new = loss(X[fit], y[fit], fit), loss(X[fit], y[fit], new)
    own, largest = [], 0
    for i, j in zip(range(200), spare):          # replace case i by j
        swap = fit.copy()
        swap[i] = j
        own.append(loss(X[swap], y[swap], fit[[i]])[0] - on_fit[i])
        change = np.abs(loss(X[swap], y[swap], new) - on_new)
        largest = max(largest, change.max())
    print(f"{name:8s} gap {on_new.mean() - on_fit.mean():.3f}  own case "
          f"{np.mean(own):.3f}  largest change {largest:.3f}")
