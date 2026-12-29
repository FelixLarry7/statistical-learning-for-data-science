import numpy as np
import pandas as pd

d = pd.read_csv("ghana_linear.csv")
y = d["security"].to_numpy()
X = np.column_stack([np.ones(len(d)), np.log2(d["consumption"] / 43),
                     d["business"], d["loan"]])
n, p = X.shape
A = np.linalg.inv(X.T @ X)
b = A @ X.T @ y
e = y - X @ b
h = np.sum((X @ A) * X, axis=1)                 # leverages

def errors(middle):
    return np.sqrt(np.diag(A @ middle @ A)).round(4)

scores = pd.DataFrame(X * e[:, None]).groupby(d["village"]).sum()
J = len(scores)
small = J / (J - 1) * (n - 1) / (n - p)
print("coefficients", b.round(4))
print("classical   ", errors(X.T @ X * (e @ e) / (n - p)))
print("HC0         ", errors(X.T @ (X * (e**2)[:, None])))
print("HC3         ", errors(X.T @ (X * ((e / (1 - h))**2)[:, None])))
print("by village  ", errors(small * scores.T @ scores))
