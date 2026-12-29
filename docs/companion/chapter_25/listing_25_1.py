import doubleml as dml
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# levels: high-yielding against traditional, same village and season
r = pd.read_csv("rice_farms.csv")
r = r[r.varieties != "mixed"].reset_index(drop=True)
r["hyv"] = (r.varieties == "high").astype(float)
r["lsize"] = np.log(r["size"])
r = r.join(pd.get_dummies(r.village + r.wave.astype(str), dtype=float))
x = ["lsize", "own", "bim"] + [c for c in r if c[-1].isdigit()]
data = dml.DoubleMLData(r, "lyield", "hyv", x, cluster_cols="farm")
forest = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5,
                               random_state=1)
np.random.seed(2502)
m = dml.DoubleMLPLR(data, forest, forest, n_folds=5, n_rep=5).fit()
print(f"levels: {m.coef[0]:.3f} ({m.se[0]:.3f})")

# changes: farms that switched against farms that stayed traditional
s = pd.read_csv("switchers.csv")                 # folds keep farms whole
folds = [(np.where(s.fold != k)[0], np.where(s.fold == k)[0])
         for k in range(1, 6)]
lagged = [c for c in s if c.startswith("l_")]
for name, group in (("village and season", ["village", "wave"]),
                    ("village by season", ["vw"])):
    d = s[["dy", "sw"] + lagged].join(
        pd.get_dummies(s[group].astype(str), dtype=float))
    data = dml.DoubleMLData(d, "dy", "sw")
    m = dml.DoubleMLPLR(data, LinearRegression(), LinearRegression(),
                        draw_sample_splitting=False)
    m.set_sample_splitting([folds])
    m.fit()
    print(f"changes, {name}: {m.coef[0]:.4f} ({m.se[0]:.3f})")
