import numpy as np

rng = np.random.default_rng(1710)
n, effect = 200_000, 1.0
logistic = lambda t: 1 / (1 + np.exp(-t))

def difference(y, d):
    return y[d == 1].mean() - y[d == 0].mean()

def adjusted(y, d, u, strata=50):       # the identification formula
    cut = np.quantile(u, np.linspace(0, 1, strata + 1)[1:-1])
    group = np.searchsorted(cut, u)
    size = np.bincount(group, minlength=strata) / len(u)
    mean = [np.bincount(group, (d == a) * y, strata)
            / np.bincount(group, d == a, strata) for a in (0, 1)]
    return size @ (mean[1] - mean[0])

print("strength  confounding: raw, adjusted   selection: raw, adjusted")
for c in (0.0, 0.5, 1.0, 2.0):
    u = rng.normal(size=n)                          # say, ambition
    noise = rng.normal(size=n)
    d = rng.random(n) < logistic(c * u)             # u drives treatment
    y = effect * d + u + noise
    e = rng.random(n) < 0.5                         # a fair coin
    z = effect * e + u + noise
    seen = rng.random(n) < logistic(c * (2 * e - 1 + u))   # who is seen
    print(f"{c:6.1f} {difference(y, d):18.2f} {adjusted(y, d, u):8.2f}"
          f" {difference(z[seen], e[seen]):20.2f}"
          f" {adjusted(z[seen], e[seen], u[seen]):8.2f}")
