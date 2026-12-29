import numpy as np

def average_effect(X, D, Y, fold, outcome, propensity, clip=0.05):
    """Estimate, standard error, scores. fold=None: no cross-fitting."""
    n = len(Y)
    g1, g0, m = np.empty(n), np.empty(n), np.empty(n)
    everyone = np.ones(n, dtype=bool)
    parts = ([(everyone, everyone)] if fold is None else
             [(fold != k, fold == k) for k in np.unique(fold)])
    for learn, use in parts:
        for d, g in ((1, g1), (0, g0)):
            i = learn & (D == d)
            g[use] = outcome().fit(X[i], Y[i]).predict(X[use])
        fitted = propensity().fit(X[learn], D[learn])
        m[use] = fitted.predict_proba(X[use])[:, 1]
    m = np.clip(m, clip, 1 - clip)
    phi = (g1 - g0 + D*(Y - g1)/m
           - (1 - D)*(Y - g0)/(1 - m))
    theta = phi.mean()
    return theta, phi.std()/np.sqrt(n), phi - theta
