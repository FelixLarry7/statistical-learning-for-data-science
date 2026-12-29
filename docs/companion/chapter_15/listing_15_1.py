import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

d = pd.read_csv("hunger_forecasts.csv")          # households in new villages
y = d["hungry"].to_numpy()

def brier(q):
    return ((y - q) ** 2).mean()

def logarithmic(q):
    return -np.log(np.where(y == 1, q, 1 - q)).mean()

def area(q):
    rank = pd.Series(q).rank().to_numpy()
    n1, n0 = y.sum(), (1 - y).sum()
    return (rank[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

for name in ("logistic", "boosted"):
    q = d[name].to_numpy()
    fitted = IsotonicRegression().fit(q, y).predict(q)
    spread = brier(np.full(len(y), y.mean()))
    print(f"\n{name}: Brier {brier(q):.4f}  log {logarithmic(q):.4f}"
          f"  area {area(q):.3f}\n  miscalibration "
          f"{brier(q) - brier(fitted):.4f}  discrimination "
          f"{spread - brier(fitted):.4f}  uncertainty {spread:.4f}")
    for g in np.array_split(np.argsort(q, kind="stable"), 10):
        share = y[g].mean()
        sums = pd.Series(y[g] - share).groupby(d.village.to_numpy()[g]).sum()
        J = len(sums)                            # villages in this group
        se = np.sqrt(J / (J - 1) * (sums**2).sum()) / len(g)
        print(f"  forecast {q[g].mean():.2f}  hungry {share:.2f}"
              f"  plus or minus {1.96 * se:.2f}")
