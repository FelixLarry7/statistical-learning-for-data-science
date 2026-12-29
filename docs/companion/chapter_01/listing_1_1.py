import numpy as np
from scipy import stats

J, m, rho, reps = 30, 20, 0.10, 2000     # villages, households, ICC
rng = np.random.default_rng(101)
village = rng.normal(0, np.sqrt(rho), (reps, J, 1))
y = village + rng.normal(0, np.sqrt(1 - rho), (reps, J, m))

n, mean = J * m, y.mean(axis=(1, 2))
naive = y.std(axis=(1, 2), ddof=1) / np.sqrt(n)
means = y.mean(axis=2)                                # one per village
clustered = means.std(axis=1, ddof=1) / np.sqrt(J)

cover = lambda se, df: np.mean(
    np.abs(mean) <= stats.t.ppf(0.975, df) * se)
deff = 1 + (m - 1) * rho
print(f"design effect {deff:.2f}, effective size {n / deff:.0f}")
print(f"variance ratio {mean.var() * n:.2f}")
print(f"naive {cover(naive, n - 1):.3f}, "
      f"by village {cover(clustered, J - 1):.3f}")
