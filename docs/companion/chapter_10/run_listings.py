"""Runs Listings 10.1, 10.3 and 10.4 exactly as printed, on the chapter data. Usage: python run_listings.py"""
import os, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); d = pd.read_csv(os.path.join(H, "data", "ch10_design.csv"))
ns = {"y": d["y"].to_numpy(), "X": np.asfortranarray(d[[f"x{j}" for j in range(1, 51)]].to_numpy())}
for k in ("10_1", "10_3", "10_4"): exec(open(os.path.join(H, "listings", f"listing_{k}.py")).read(), ns)
X, y, lam, rho = ns["X"], ns["y"], ns["lam"], ns["rho"]; b, sweeps = ns["descend"](X, y, lam)
print("violation of the scikit-learn lasso:", ns["violation"](X, y, ns["lasso"].coef_, lam)); print("Listing 10.4:", sweeps, "sweeps; gap to scikit-learn", np.abs(b - ns["lasso"].coef_).max()); print("selected:", np.flatnonzero(b) + 1)
