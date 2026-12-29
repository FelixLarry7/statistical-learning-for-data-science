import numpy as np
import pandas as pd
from scipy import stats

p = pd.read_csv("cpi_items.csv", index_col="month")["SA0"]
known = p.notna().to_numpy()                      # October 2025 is missing
index = np.exp(np.log(p).interpolate())           # used for lags only
y = (100 * (index / index.shift(12) - 1)).to_numpy()
month, n = p.index.to_numpy(), len(p)
LAGS, ALPHA = (0, 1, 2, 3, 6, 11), 0.2
lags = np.column_stack([np.ones(n)] + [np.roll(y, k) for k in LAGS])
first, start = 23, list(month).index("1998-01")

def rolling(h):
    """Forecast at t for t+h, from pairs whose outcome is known at t."""
    rows = []
    for t in range(start, n - h):
        if not (known[t] and known[t + h]):
            continue
        s = np.arange(first, t - h + 1)
        s = s[known[s] & known[s + h]]
        b = np.linalg.lstsq(lags[s], y[s + h] - y[s], rcond=None)[0]
        rows.append((t, y[t + h] - y[t], y[t + h] - y[t] - lags[t] @ b))
    return pd.DataFrame(rows, columns=["t", "none", "ar"])

def compare(a, b, h):
    """Diebold-Mariano test, corrected as in Harvey et al. (1997)."""
    d = a ** 2 - b ** 2
    m, c = len(d), d - d.mean()
    v = sum((1 if k == 0 else 2) * c[k:] @ c[:m - k] for k in range(h)) / m
    z = d.mean() / np.sqrt(v / m)
    z *= np.sqrt((m + 1 - 2 * h + h * (h - 1) / m) / m)
    return 2 * stats.t.sf(abs(z), m - 1)

for h in (1, 3, 12):
    e = rolling(h)
    size = np.abs(e.ar.to_numpy())
    half = np.full(len(e), np.nan)                # from errors seen so far
    for i, t in enumerate(e.t):
        seen = np.sort(size[e.t + h <= t])
        if len(seen) >= 24:
            half[i] = seen[min(int(np.ceil((len(seen) + 1) * (1 - ALPHA))),
                               len(seen)) - 1]
    year = np.array([int(month[t + h][:4]) for t in e.t])
    hit, new = size <= half, year >= 2003
    rmse = [np.sqrt(np.mean(e[c][new] ** 2)) for c in ("none", "ar")]
    test = compare(e.none[new].to_numpy(), e.ar[new].to_numpy(), h)
    print(f"{h:2} months: no change {rmse[0]:.2f}, lags {rmse[1]:.2f},",
          f"p = {test:.2f}; covered {100 * hit[new].mean():.0f}%:",
          *(f"{a}-{b} {100 * hit[(year >= a) & (year <= b)].mean():.0f}"
            for a, b in ((2008, 2009), (2010, 2019), (2021, 2022))))
