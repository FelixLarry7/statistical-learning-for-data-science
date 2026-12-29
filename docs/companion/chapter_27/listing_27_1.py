import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier as Boost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

d = pd.read_csv("credit.csv")
x = pd.DataFrame({"limit": np.log(d.limit)})
for e in ("graduate", "school", "other"):
    x[e] = 1.0 * (d.education == e)
for i in range(1, 7):                              # 1 is September, 6 April
    s = d[f"status{i}"]
    x[f"late{i}"], x[f"any{i}"] = s.clip(lower=0), 1.0 * (s > 0)
    x[f"two{i}"], x[f"none{i}"], x[f"full{i}"] = s >= 2, s == -2, s == -1
    x[f"use{i}"] = (d[f"bill{i}"] / d.limit).clip(-0.2, 1.5)
    x[f"paid{i}"] = np.log1p(d[f"paid{i}"])
x["times"] = x[[f"any{i}" for i in range(1, 7)]].sum(axis=1)
fit, cal, test = (d.part == k for k in ("fit", "calib", "test"))
scale = StandardScaler().fit(x[fit])
z = pd.DataFrame(scale.transform(x), columns=x.columns)
z.assign(part=d.part, default=d.default).to_csv("features.csv", index=False)

lasso = dict(C=0.23357, penalty="l1", solver="saga", max_iter=3000)
models = {"lasso": LogisticRegression(**lasso),
          "balanced lasso":
              LogisticRegression(class_weight="balanced", **lasso),
          "forest": RandomForestClassifier(500, random_state=1, n_jobs=2),
          "naive Bayes": GaussianNB(),
          "boosting":
              Boost(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                    min_samples_leaf=50, random_state=1)}

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return sm.add_constant(np.log(p / (1 - p)))

def report(p, y):
    value = np.where(p < 1 / 6, np.where(y == 0, 1, -5), 0).mean()
    return (f"mean {100 * p.mean():.1f}  Brier {np.mean((p - y) ** 2):.3f}"
            f"  value {100 * value:.1f}")

print("observed share of defaults", round(100 * d.default[test].mean(), 1))
y = d.default
for name, m in models.items():
    data = z if name != "forest" else x
    p = m.fit(data[fit], y[fit]).predict_proba(data)[:, 1]
    recal = sm.Logit(y[cal], logit(p[cal])).fit(disp=0)
    print(name, "| area", round(roc_auc_score(y[test], p[test]), 3))
    print("   as fitted:   ", report(p[test], y[test]))
    q = recal.predict(logit(p[test]))
    print("   recalibrated:", report(q, y[test]))
