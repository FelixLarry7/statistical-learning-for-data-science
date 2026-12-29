import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(910)
def mean_y(x):
    return 5 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 2 * x[:, 2] + x[:, 3]

new = rng.random((200, 8))                   # fixed new cases
def two_trees(m):                            # one sample, two trees
    x = rng.random((300, 8))
    y = mean_y(x) + rng.normal(size=300)
    fits = []
    for _ in range(2):
        i = rng.integers(0, 300, 300)        # bootstrap
        tree = DecisionTreeRegressor(max_features=m, min_samples_leaf=3,
                                     random_state=int(rng.integers(1e9)))
        fits.append(tree.fit(x[i], y[i]).predict(new))
    return fits

for m in (1, 2, 4, 8):
    a = np.array([two_trees(m) for _ in range(300)])   # sample, tree, case
    d = a - a.mean(axis=0)
    var = (d**2).mean()
    cov = (d[:, 0] * d[:, 1]).mean()
    bias2 = ((a.mean(axis=(0, 1)) - mean_y(new)) ** 2).mean()
    print(f"m={m}  tree variance {var:.2f}  correlation {cov / var:.3f}  "
          f"bias2 {bias2:.2f}  error with 500 trees "
          f"{bias2 + cov + (var - cov) / 500:.2f}")
