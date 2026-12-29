"""Runs Listings 19.1, 19.2 and 19.4 exactly as printed, on the chapter sample. Usage: python run_listings.py"""
import os, sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); H = os.path.dirname(os.path.abspath(__file__)); s = pd.read_csv(os.path.join(H, "data", "ch19_sample.csv"))
x = s[["x1", "x2", "x3"]].to_numpy(); ns = {"X": np.column_stack([x, x**2]), "D": s.d.to_numpy(), "Y": s.y.to_numpy(), "fold": s.fold.to_numpy()}
def run(k): exec(open(os.path.join(H, "listings", f"listing_19_{k}.py")).read(), ns)
run(1); run(2); m, t, e = ns["model"], ns["theta"], ns["se"]; p = m.sensitivity_params
out = {"theta": float(t), "se": float(e), "doubleml_theta": float(m.coef[0]), "doubleml_se": float(m.se[0]), "gap": float(max(abs(m.coef[0] - t), abs(m.se[0] - e))),
       "lower": float(np.ravel(p["theta"]["lower"])[0]), "upper": float(np.ravel(p["theta"]["upper"])[0]), "rv": float(np.ravel(p["rv"])[0]), "rva": float(np.ravel(p["rva"])[0])}
run(4); out["coverage"] = {f"{k} neighbours, {'with' if c else 'without'}": v for (k, c), v in ns["table"].items()}
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(H, "outputs", "python_listings.json"), "w"), indent=1)
