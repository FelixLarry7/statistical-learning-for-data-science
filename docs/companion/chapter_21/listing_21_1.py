import numpy as np
import pandas as pd

s = pd.read_csv("households.csv")
X = np.column_stack([np.ones(len(s)), s.loc[:, "consumption":]])
poor = (s.spend < 60).to_numpy(float)             # dollars a month
later = (0.8 * s.spend < 60).to_numpy(float)      # a bad harvest: 20% less
rng = np.random.default_rng(2110)

def forecast(b, X):
    return 1 / (1 + np.exp(-X @ b))

def fit(X, y, w, steps=30):                       # weighted logistic
    b = np.zeros(X.shape[1])
    for _ in range(steps):
        p = forecast(b, X)
        H = (X * (w * p * (1 - p))[:, None]).T @ X
        b += np.linalg.solve(H, X.T @ (w * (y - p)))
    return b

order = rng.permutation(len(s))
old, rest = order[:4709], order[4709:]            # survey, new districts
tilt = np.exp(-np.clip(s.consumption.to_numpy()[rest], -3, 3))
new = rng.choice(rest, 4000, p=tilt / tilt.sum())
plain = fit(X[old], poor[old], np.ones(len(old)))

side = np.r_[np.zeros(len(old)), np.ones(len(new))]
where = fit(X[np.r_[old, new]], side, np.ones(len(side)))
q = forecast(where, X[old])                       # looks like the new?
w = q / (1 - q)
w /= w.mean()
again = fit(X[old], poor[old], w)

print(f"worth {w.sum()**2 / (w**2).sum():.0f} of {len(old)} households")
print("share poor:           true   plain   again")
for name, y in (("poorer districts", poor), ("and a bad harvest", later)):
    means = [y[new].mean(), forecast(plain, X[new]).mean(),
             forecast(again, X[new]).mean()]
    print(f"{name:18s}", *(f"{m:7.3f}" for m in means))
