import numpy as np

def violation(X, y, b, lam, rho=1.0):
    """Largest breach of the optimality conditions."""
    n = len(y)
    g = X.T @ (y - X @ b)/n - lam*(1 - rho)*b
    on = b != 0
    active = np.abs(g[on] - rho*lam*np.sign(b[on]))
    idle = np.abs(g[~on]) - rho*lam
    return max(active.max(initial=0), idle.max(initial=0))
