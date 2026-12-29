import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = pd.read_csv("us_maize.csv")                  # one row: county and year
y, year = np.log(d["yield"].to_numpy()), d.year.to_numpy()
soil = ["awc", "bulk_density", "drainage_class"]
simple = d[["gdd", "hot", "rain", "year"] + soil].assign(r2=d.rain ** 2)
full = d.drop(columns=["adm_id", "state", "yield", "random", "block"])

def function(tr, te):
    m = make_pipeline(StandardScaler(), LinearRegression())
    return m.fit(simple[tr], y[tr]).predict(simple[te])

def boosting(tr, te):
    m = HistGradientBoostingRegressor(learning_rate=0.06, max_iter=500,
        max_leaf_nodes=24, min_samples_leaf=20, l2_regularization=1,
        random_state=1)
    return m.fit(full[tr], y[tr]).predict(full[te])

late = year >= 2011                              # the same test cases
designs = {
    "random": [(d.random != k, (d.random == k) & late)
               for k in range(1, 11)],
    "states": [(d.block != k, (d.block == k) & late)
               for k in range(1, 11)],
    "forward": [(year < t, year == t) for t in range(2011, 2024)]}
truth = np.exp(y)
for name, model in (("function", function), ("boosting", boosting)):
    for design, splits in designs.items():
        p = np.full(len(d), np.nan)
        for tr, te in splits:
            p[te] = np.exp(model(tr, te))
        e = (p - truth)[late]
        r2 = 1 - np.mean(e ** 2) / np.var(truth[late])
        rmse = np.sqrt(np.mean(e ** 2))
        print(f"{name} {design:8s} R2 {r2:.2f}  RMSE {rmse:.2f}")
