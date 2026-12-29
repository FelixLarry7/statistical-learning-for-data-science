import numpy as np
from numpy.polynomial import legendre

n, sigma, reps = 40, 0.5, 2000
mu = lambda x: np.sin(np.pi * x) + 0.6 * x
x = (np.arange(n) + 0.5) * 2 / n - 1            # 40 even positions
new = (np.arange(1000) + 0.5) / 500 - 1         # new cases, uniform
rng = np.random.default_rng(401)
y = mu(x) + rng.normal(0, sigma, (reps, n))

for degree in (0, 1, 3, 5, 9, 15):
    A = legendre.legvander(x, degree)
    B = legendre.legvander(new, degree)
    coef = np.linalg.lstsq(A, y.T, rcond=None)[0]
    train = np.mean((y.T - A @ coef) ** 2)
    fit = B @ coef                              # one column a sample
    bias2 = np.mean((fit.mean(axis=1) - mu(new)) ** 2)
    var = np.mean(fit.var(axis=1))
    print(f"degree {degree:2d}  training {train:.3f}  bias2 {bias2:.3f}"
          f"  variance {var:.3f}  new case {bias2 + var + sigma**2:.3f}")
