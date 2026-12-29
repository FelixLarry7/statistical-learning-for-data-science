import numpy as np
import pandas as pd

d = pd.read_csv("village_features.csv")
y = (d.log_consumption - d.log_consumption.mean()).to_numpy()
X = d.iloc[:, 2:].to_numpy()                # 15 standardised features
n, p, omega = *X.shape, 0.1                 # prior sd of a coefficient
values, U = np.linalg.eigh(X.T @ X)
c = U.T @ (X.T @ y)

def chain(seed, draws=5000, warmup=500):
    rng = np.random.default_rng(seed)
    beta, kept = rng.normal(size=p), []     # start far from the answer
    for t in range(draws + warmup):
        rss = ((y - X @ beta) ** 2).sum()
        s2 = rss / 2 / rng.gamma((n - 1) / 2)            # sigma^2 | beta
        precision = values / s2 + 1 / omega**2
        noise = rng.normal(size=p) / precision**0.5
        beta = U @ (c / s2 / precision + noise)          # beta | sigma^2
        kept.append(np.r_[beta, s2**0.5])
    return np.array(kept[warmup:])

z = np.stack([chain(s) for s in range(1, 5)])            # 4 chains
within = z.var(axis=1, ddof=1).mean(axis=0)
between = z.mean(axis=1).var(axis=0, ddof=1)
rhat = np.sqrt(1 - 1 / z.shape[1] + between / within)
z = z.reshape(-1, p + 1)
low, high = np.quantile(z, [0.025, 0.975], axis=0)
print("largest R-hat", rhat.max().round(3))
for j, name in enumerate([*d.columns[2:], "sigma"]):
    print(f"{name:10s} {z[:, j].mean():7.3f}  sd {z[:, j].std():.3f}"
          f"  [{low[j]:6.3f}, {high[j]:6.3f}]")
