import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as Boost

d = pd.read_csv("demand.csv", parse_dates=["date"])
d["ratio"] = d.trips / d.level           # level: mean of the last week
month = d.date.dt.to_period("M")
test = d.date >= "2012-04-01"
known = ["hour", "weekday", "workday", "holiday", "month", "like_days",
         "lag_1", "lag_2", "lag_7", "trend", "yesterday", "temp_before",
         "humidity_before", "wind_before", "weather_before"]
weather = ["temp", "humidity", "wind", "weather"]  # of the day itself

def boosting(q, x):
    """Quantile q for every test month, from all months before it."""
    out = pd.Series(np.nan, d.index)
    for m in month[test].unique():
        now, past = month == m, month < m
        fit = Boost(loss="quantile", quantile=q, max_iter=200,
                    learning_rate=0.06, max_leaf_nodes=15,
                    min_samples_leaf=40, random_state=1)
        fit.fit(d.loc[past, x], d.ratio[past])
        out[now] = fit.predict(d.loc[now, x])
    return (out * d.level).clip(lower=0)[test]

def like_days(q):
    """Quantile q of the last 20 days of the same kind, hour by hour."""
    g = d.groupby(["workday", "hour"]).ratio
    r = g.transform(lambda s: s.shift(1).rolling(20).quantile(q))
    return (r * d.level)[test]

y, short, idle = d.trips[test], 4, 1              # unit costs
best = short / (short + idle)                     # the critical quantile
for name, f in (("like days", like_days),
                ("boosting", lambda q: boosting(q, known)),
                ("boosting, weather known",
                 lambda q: boosting(q, known + weather))):
    middle, order = f(0.5), f(best)
    cost = [short * (y - a).clip(lower=0) + idle * (a - y).clip(lower=0)
            for a in (middle, order)]
    print(f"{name}: error {(y - middle).abs().mean():.1f},"
          f" covered {100 * (y <= order).mean():.0f}%,"
          f" cost at the median {cost[0].mean():.0f},"
          f" at the critical quantile {cost[1].mean():.0f}")
