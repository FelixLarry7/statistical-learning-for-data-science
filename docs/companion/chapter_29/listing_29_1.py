import doubleml as dml
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

d = pd.read_csv("graduation.csv")
d = d[d.index_second.notna()].reset_index(drop=True)
before = list(d.loc[:, "cons":"index_before"])       # before the programme
x = pd.concat([d[before + ["share"]],
               pd.get_dummies(d.country, dtype=float)], axis=1)
rng = np.random.default_rng(2901)         # whole villages in a fold
village = d.village.unique()
part = pd.Series(rng.permutation(len(village)) % 5, village)
fold = d.village.map(part).to_numpy()
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]

def clustered(psi):                                  # errors by village
    s = pd.Series(psi).groupby(d.village).sum()
    return np.sqrt((s ** 2).sum() * len(s) / (len(s) - 1)) / len(d)

data = dml.DoubleMLData(x.assign(y=d.index_second, a=d.assigned), "y", "a")
kw = dict(n_estimators=300, min_samples_leaf=10, max_features=1/3,
          random_state=1, n_jobs=2)
for known in (True, False):
    m = dml.DoubleMLIRM(data, RandomForestRegressor(**kw),
                        RandomForestClassifier(**kw),
                        draw_sample_splitting=False)
    m.set_sample_splitting(folds)
    lottery = {"a": {"ml_m": d[["share"]].to_numpy()}}
    m.fit(external_predictions=lottery if known else None)
    print("lottery known  " if known else "lottery learned",
          f"{m.coef[0]:.3f} ({clustered(m.psi[:, 0, 0]):.3f})")

weight = d.assigned / d.share - (1 - d.assigned) / (1 - d.share)
raw = d.index_second * weight
print("weights alone  ",
      f"{raw.mean():.3f} ({clustered(raw - raw.mean()):.3f})")
