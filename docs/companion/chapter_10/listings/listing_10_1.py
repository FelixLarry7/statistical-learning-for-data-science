import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet

n, p = X.shape
lam, rho = 0.15, 0.50
opts = dict(fit_intercept=False, tol=1e-14, max_iter=100_000)

# Ridge() minimises RSS + alpha*||b||^2, so alpha = n*lam
ridge = Ridge(alpha=n*lam, fit_intercept=False).fit(X, y)
lasso = Lasso(alpha=lam, **opts).fit(X, y)
enet = ElasticNet(alpha=lam, l1_ratio=rho, **opts).fit(X, y)

# Compare ridge with the closed form of Proposition 10.1
closed = np.linalg.solve(X.T @ X + n*lam*np.eye(p), X.T @ y)
assert np.abs(ridge.coef_ - closed).max() < 1e-10
