# Builds chile_households.csv from the Casen 2017 person file. See readme.txt for the file and its source.
import numpy as np
import pandas as pd

p = pd.read_stata("casen_2017.dta", convert_categoricals=False)   # official person file
p = p[p.pobreza.notna()]                      # leaves out 208 live-in domestic workers
g = p.groupby("folio")
h = p[p.pco1 == 1].set_index("folio").copy()  # one row per household: its head
bed = h.v30a.where(h.v28 > 1, h.v27a)
bed = bed.where(bed < 99)
d = pd.DataFrame({"region": h.region, "stratum": h.varstrat, "psu": pd.factorize(h.varunit)[0] + 1,
    "weight": h.expr, "income": (h.ytotcorh / h.numper ** 0.7).round(0), "poor": (h.pobreza < 3).astype(int),
    "urban": (h.zona == 1).astype(int), "size": h.numper, "children": g.edad.apply(lambda a: (a < 15).sum()),
    "elderly": g.edad.apply(lambda a: (a >= 65).sum()), "head_age": h.edad, "head_female": (h.sexo == 2).astype(int),
    "head_school": h.esc.fillna(h.esc.median()), "head_indigenous": (h.r3 < 10).astype(int),
    "head_partner": (h.ecivil <= 3).astype(int), "crowding": (h.numper / bed.clip(lower=1).fillna(2)).round(2),
    "flat": h.v1.isin([4, 5]).astype(int), "hut": (h.v1 >= 6).astype(int), "light_walls": (h.v2 >= 4).astype(int),
    "bare_floor": (h.v4 >= 4).astype(int), "no_mains_water": (h.v20 >= 4).astype(int), "no_sewer": (h.v23 >= 2).astype(int),
    "owner": (h.v13 <= 4).astype(int), "small": (h.v12 <= 2).astype(int), "wood_stove": h.v36a.isin([4, 5]).astype(int),
    "broadband": (h.r17a == 1).astype(int), "cars": h.r15.where(h.r15 < 9).fillna(0).clip(upper=3).astype(int)})
whole = ["region", "stratum", "weight", "size", "head_age"]
d[whole] = d[whole].astype(int)               # written as 39, not 39.0
d.to_csv("chile_households.csv", index=False)
