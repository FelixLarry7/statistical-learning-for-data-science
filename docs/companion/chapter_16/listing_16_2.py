import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from mapie.regression import SplitConformalRegressor

d = pd.read_csv("six_countries.csv")
y = d.pop("consumption").to_numpy()
X = pd.get_dummies(d, drop_first=True).to_numpy(float)
order = np.random.default_rng(1610).permutation(len(y))
fit, cal, new = np.split(order, [len(y) // 2, 3 * len(y) // 4])

rule = LinearRegression().fit(X[fit], y[fit])
conformal = SplitConformalRegressor(rule, confidence_level=0.90,
                                    conformity_score="absolute", prefit=True)
conformal.conformalize(X[cal], y[cal])
point, limits = conformal.predict_interval(X[new])
low, high = limits[:, 0, 0], limits[:, 1, 0]
print(f"half width {np.ptp(limits[0, :, 0]) / 2:.2f}  "
      f"covered {((low <= y[new]) & (y[new] <= high)).mean():.3f}")
