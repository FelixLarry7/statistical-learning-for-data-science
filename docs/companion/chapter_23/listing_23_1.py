import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

h = pd.read_csv("chile_households.csv")          # one row per household
X = h.drop(columns=["region", "stratum", "psu", "weight", "income",
                    "poor"])
y, w = h.poor.to_numpy(), (h.weight / h.weight.mean()).to_numpy()
region = h.region.to_numpy()
rng = np.random.default_rng(2301)                # five folds of clusters
fold = rng.permutation(np.arange(h.psu.max()) % 5)[h.psu - 1]

def logit(tr):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=np.inf))
    return m.fit(X[tr], y[tr], logisticregression__sample_weight=w[tr])

def boost(tr):
    m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250,
        max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=10,
        random_state=1)
    return m.fit(X[tr], y[tr], sample_weight=w[tr])

for name, fit in (("logistic", logit), ("boosting", boost)):
    for design, group in (("clusters", fold), ("regions", region)):
        p = np.zeros(len(h))
        for g in np.unique(group):          # forecast what was left out
            test = group == g
            p[test] = fit(~test).predict_proba(X[test])[:, 1]
        level = [100 * np.average(p[region == r], weights=w[region == r])
                 for r in (9, 12)]          # La Araucania, Magallanes
        auc = roc_auc_score(y, p, sample_weight=w)
        print(f"{name} {design:9s}{auc:.3f}{level[0]:6.1f}{level[1]:6.1f}")
for r in (9, 12):
    share = np.average(y[region == r], weights=w[region == r])
    print(f"region {r}: {100 * share:.1f} per cent are poor")
