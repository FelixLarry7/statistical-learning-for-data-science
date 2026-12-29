from sklearn.neighbors import (KNeighborsClassifier,
                               KNeighborsRegressor)

def coverage(k, crossfit, draws=300, n=500):
    hit = 0
    for r in range(draws):
        rng = np.random.default_rng([19, k, r])
        X = rng.uniform(size=(n, 3))
        m = 1/(1 + np.exp(-1.5*(X[:, 0] - .5) - X[:, 1] + .5))
        D = (rng.uniform(size=n) < m).astype(int)
        Y = (2*X[:, 0] + X[:, 1]**2 + D*(1 + X[:, 2])
             + rng.standard_normal(n))          # average effect 1.5
        fold = rng.permutation(np.arange(n) % 5) if crossfit else None
        t, se, _ = average_effect(
            X, D, Y, fold, lambda: KNeighborsRegressor(k),
            lambda: KNeighborsClassifier(k))
        hit += abs(t - 1.5) <= 1.96*se
    return 100*hit/draws

table = {(k, c): coverage(k, c) for k in (2, 15) for c in (False, True)}
