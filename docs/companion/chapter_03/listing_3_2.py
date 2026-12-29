import numpy as np
from scipy.stats import binom

n = 400
for p in (0.50, 0.05):
    v = p * (1 - p)
    for t in (0.02, 0.04, 0.06):
        exact = binom.sf(round(n * (p + t)) - 1, n, p)
        hoeffding = np.exp(-2 * n * t**2)
        bernstein = np.exp(-n * t**2 / (2 * v + 2 * (1 - p) * t / 3))
        print(f"p={p:.2f} t={t:.2f}  exact {exact:.1e}  "
              f"Hoeffding {hoeffding:.1e}  Bernstein {bernstein:.1e}")
