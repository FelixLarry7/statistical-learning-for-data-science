import numpy as np
import pandas as pd

d = pd.read_csv("ghana_columns.csv")

def look(rows, names):
    X, y = rows[names].to_numpy(), rows["security"].to_numpy()
    scale = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / scale
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    slope = Vt.T @ ((U.T @ y) / s) / scale
    fit = y.mean() + Z @ (slope * scale)
    rss = np.sum((y - fit) ** 2) / (len(y) - len(names) - 1)
    se = np.sqrt(rss * ((Vt.T / s) ** 2).sum(axis=1)) / scale
    print(len(y), names, "smallest", round(s[-1] / len(y) ** 0.5, 5),
          "condition", round(s[0] / s[-1], 1))
    print("   per $100:", (100 * slope).round(2), (100 * se).round(2))
    return fit

two = look(d, ["food", "other"])
three = look(d, ["food", "other", "total"])
gap = (d["total"] - d["food"] - d["other"]).abs()
look(d[gap <= 0.02], ["food", "other", "total"])
move = np.sort(np.abs(two - three))
print("change in fitted values: median", move[len(move) // 2].round(4),
      " third largest", move[-3].round(4), " largest", move[-1].round(4))
