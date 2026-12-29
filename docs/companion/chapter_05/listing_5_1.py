import numpy as np

delta, reps = 0.05, 2000
rng = np.random.default_rng(501)

def largest_gap(n):
    """Largest |empirical - true| error over all rules 1{x > t}."""
    x = np.sort(rng.random(n))
    y = rng.random(n) < np.where(x > 0.5, 0.8, 0.2)
    below = np.concatenate([[0], np.cumsum(y)])     # ones at or below t
    above = np.concatenate([[0], np.cumsum(~y)])
    empirical = (below + (~y).sum() - above) / n
    edge = np.concatenate([[0], x, [1]])
    true = lambda t: 0.2 + 0.6 * np.abs(t - 0.5)
    left, right = edge[:-1], edge[1:]
    gap = np.maximum(abs(empirical - true(left)),
                     abs(empirical - true(right)))
    cross = (left < 0.5) & (right > 0.5)            # the kink of the risk
    return max(gap.max(), abs(empirical[cross] - 0.2).max(initial=0))

for n in (100, 1000, 10000):
    gaps = [largest_gap(n) for _ in range(reps)]
    one = np.sqrt(np.log(2 / delta) / (2 * n))
    finite = np.sqrt((np.log(101) + np.log(2 / delta)) / (2 * n))
    vc = np.sqrt(8 / n * (np.log(2 * np.e * n) + np.log(4 / delta)))
    print(f"n={n:5d}  gap: mean {np.mean(gaps):.3f}, 95% "
          f"{np.quantile(gaps, 0.95):.3f}  bounds: one rule {one:.3f}"
          f"  101 rules {finite:.3f}  VC {vc:.3f}")
