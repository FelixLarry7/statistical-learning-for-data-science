import numpy as np
import pandas as pd

d = pd.read_csv("six_countries.csv")
y = d.pop("consumption").to_numpy()
country = d["country"].to_numpy()
X = pd.get_dummies(d, drop_first=True).to_numpy(float)
X = np.column_stack([np.ones(len(y)), X])
alpha = 0.10

order = np.random.default_rng(1610).permutation(len(y))
fit, cal, new = np.split(order, [len(y) // 2, 3 * len(y) // 4])

beta = np.linalg.lstsq(X[fit], y[fit], rcond=None)[0]    # any rule will do
score = np.abs(y - X @ beta)

def quantile(s):                          # the rank argument
    k = int(np.ceil((1 - alpha) * (len(s) + 1)))
    return np.sort(s)[k - 1] if k <= len(s) else np.inf

q = quantile(score[cal])
print(f"n = {len(cal)}  q = {q:.2f}  covered {(score[new] <= q).mean():.3f}")
for c in np.unique(country):
    mine = score[new][country[new] == c]
    own = quantile(score[cal][country[cal] == c])       # one q a country
    print(f"{c:9s} covered {(mine <= q).mean():.3f}   with its own q = "
          f"{own:6.1f} covered {(mine <= own).mean():.3f}")
