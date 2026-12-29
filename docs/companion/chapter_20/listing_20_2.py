import numpy as np
import pandas as pd

s = pd.read_csv("constructed_study.csv")
Y, D = s.y.to_numpy(), s.treated.to_numpy(float)
country = pd.get_dummies(s.country).to_numpy(float)
names = list(s.columns[3:])                       # eight baseline variables

def residual(y, X):
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

def share(y, X, z):                               # partial R squared of z
    a, b = residual(y, X), residual(y, np.column_stack([X, z]))
    return 1 - (b @ b) / (a @ a)

def effect(X):                                    # coefficient of D
    d, nu = residual(D, X), len(Y) - X.shape[1] - 1
    e = residual(Y, np.column_stack([X, D]))
    return d @ Y / (d @ d), np.sqrt(e @ e / nu / (d @ d)), nu

def change(se, nu, ry, rd):                       # Theorem 20.6
    return se * np.sqrt(nu * ry * rd / (1 - rd))

def robustness(b, se, nu):                        # ry = rd that explain all
    f2 = (b / se) ** 2 / nu
    return (np.sqrt(f2**2 + 4 * f2) - f2) / 2

everything = np.column_stack([country, s[names]])
print("left out     effect  std.err.  robustness   R2 on Y  R2 on D change")
b, se, nu = effect(everything)
print(f"nothing     {b:7.3f} {se:9.3f} {robustness(b, se, nu):11.3f}")
for z in ("assets", "livestock", "savings"):
    X = np.column_stack([country, s[[v for v in names if v != z]]])
    b, se, nu = effect(X)
    ry = share(Y, np.column_stack([X, D]), s[z])
    rd = share(D, X, s[z])
    print(f"{z:11s} {b:7.3f} {se:9.3f} {robustness(b, se, nu):11.3f}"
          f" {ry:10.4f} {rd:8.4f} {change(se, nu, ry, rd):7.3f}")
