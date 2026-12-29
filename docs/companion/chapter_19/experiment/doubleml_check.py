"""Our estimators against the Python package DoubleML, nearest-neighbour learners, fixed folds. Usage: python doubleml_check.py OUT.csv"""
import os, sys, warnings, numpy as np, pandas as pd, doubleml as dml; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pilotB as pb; from graduation import robustness
from sklearn.neighbors import KNeighborsRegressor as R, KNeighborsClassifier as C
S = lambda f: [[(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(5)]]; rows = []
for a, k in enumerate((2, 15, 50)):
    for c in (6, 8, 10, 1):
        d = pb.data(c, 3); e = np.ones(500, bool); D = dml.DoubleMLData.from_arrays(d["X"], d["Y"], d["D"])
        T = dict(m=(d["D"], e, False), mu=(d["Y"], e, False), g=(d["Y"], e, False)) if c == 1 else dict(m=(d["D"], e, True), g1=(d["Y"], d["D"] == 1, False), g0=(d["Y"], d["D"] == 0, False))
        h = pb.nuisance(d, d["fold"], True, 1, T)[pb.LEARN[a]]; mine = pb.plr(d, h) if c == 1 else pb.ate(d, h, .05)
        o = dml.DoubleMLPLR(D, R(k), R(k), draw_sample_splitting=False) if c == 1 else dml.DoubleMLIRM(D, R(k), C(k), trimming_threshold=.05, draw_sample_splitting=False)
        o.set_sample_splitting(S(d["fold"])); o.fit(); r = dict(setting=c, neighbours=k, estimate=abs(mine[0] - o.coef[0]), standard_error=abs(mine[1] - o.se[0]))
        if c != 1 and k > 2: o.sensitivity_analysis(cf_y=.19, cf_d=.07, rho=1.); p = o.sensitivity_params; r.update(upper_bound=abs(mine[0] + mine[6] * np.sqrt(.19 * .07 / .93) - np.ravel(p["theta"]["upper"])[0]), robustness_value=abs(robustness(mine[0], mine[6]) - np.ravel(p["rv"])[0]))
        rows.append(r)
o = pd.DataFrame(rows); o.to_csv(sys.argv[1], index=False); print(o.to_string()); print("largest gaps:", o.iloc[:, 2:].max().to_dict())
