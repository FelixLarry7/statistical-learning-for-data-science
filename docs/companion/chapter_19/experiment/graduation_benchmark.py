"""Leaves out the four asset variables on purpose, to give the sensitivity analysis a yardstick. Usage: python graduation_benchmark.py pooled_hh.csv OUT.json"""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import graduation as g
h = g.sample(sys.argv[1]); drop = [b + "_bsl" for b in ("asset_index", "asset_prod_index", "asset_hh_index")] + ["control_assetindex"]
r = g.analyse(h, "asset_index", "_fup", 10, drop=drop); full = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "graduation.json")))["asset_index_fup"]
r["R2_Y"] = 1 - full["known_s2"] / r["known_s2"]; r["R2_D_learned"] = 1 - r["learned_nu2"] / full["learned_nu2"]; json.dump(r, open(sys.argv[2], "w"), indent=1); print(r)
