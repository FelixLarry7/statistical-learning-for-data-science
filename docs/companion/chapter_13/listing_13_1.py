import numpy as np
import pandas as pd

d = pd.read_csv("ghana_consumption.csv")
rng = np.random.default_rng(1310)
groups = d[["consumption", "food"]].groupby(d.village)
village = [g.to_numpy() for _, g in groups]
J, everyone = len(village), np.vstack(village)

def summaries(z):                            # mean, median, food share
    return z[:, 0].mean(), np.median(z[:, 0]), z[:, 1].sum() / z[:, 0].sum()

by_house, by_village = [], []
for _ in range(4000):
    pick = rng.integers(0, len(d), len(d))   # single households
    by_house.append(summaries(everyone[pick]))
    draw = rng.integers(0, J, J)             # whole villages
    by_village.append(summaries(np.vstack([village[j] for j in draw])))

estimate = summaries(everyone)
a, b = np.array(by_house), np.array(by_village)
for k, name in enumerate(("mean", "median", "food share")):
    low, high = np.quantile(b[:, k], [0.025, 0.975])
    print(f"{name:10s} {estimate[k]:8.4f}  se by household "
          f"{a[:, k].std():.4f}  by village {b[:, k].std():.4f}"
          f"  interval {low:.3f} {high:.3f}")
