import numpy as np
from sklearn.linear_model import Lasso

rng = np.random.default_rng(1110)
p, s, sigma, delta = 100, 5, 1.0, 0.05
beta = np.r_[np.full(s, 0.5), np.zeros(p - s)]

for n in (400, 1600, 6400):
    lam = 2 * sigma * np.sqrt(2 * np.log(2 * p / delta) / n)
    error, bound = [], []
    for _ in range(50):
        X = rng.normal(size=(n, p))
        X /= np.sqrt((X**2).mean(axis=0))          # columns of length n^0.5
        y = X @ beta + sigma * rng.normal(size=n)
        d = Lasso(alpha=lam, fit_intercept=False).fit(X, y).coef_ - beta
        kappa = np.linalg.eigvalsh(X.T @ X / n)[0]  # n > p, so usable
        error.append([(d**2).sum() ** 0.5, ((X @ d) ** 2).mean()])
        bound.append([3 * lam * s**0.5 / kappa, 9 * lam**2 * s / kappa])
    e, b = np.mean(error, axis=0), np.mean(bound, axis=0)
    print(f"n={n:5d}  coefficients {e[0]:.3f}, bound {b[0]:.2f}"
          f"   prediction {e[1]:.4f}, bound {b[1]:.3f}")
