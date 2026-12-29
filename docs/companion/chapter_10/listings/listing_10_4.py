import numpy as np

def soft(z, t):
    return np.sign(z)*max(abs(z) - t, 0.0)

def descend(X, y, lam, rho=1.0, tol=1e-12, sweeps=100_000):
    n, p = X.shape
    b, r = np.zeros(p), y.copy()
    v = (X**2).sum(axis=0)/n
    for sweep in range(1, sweeps + 1):
        largest = 0.0
        for j in range(p):
            z = X[:, j] @ r/n + v[j]*b[j]
            new = soft(z, rho*lam)/(v[j] + (1 - rho)*lam)
            if new != b[j]:
                r -= (new - b[j])*X[:, j]
                largest = max(largest, abs(new - b[j]))
                b[j] = new
        if largest < tol:
            return b, sweep
    raise RuntimeError("no convergence")
