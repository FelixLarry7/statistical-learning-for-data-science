# Builds adults.csv from the harmonised NHANES file nhanes_harmonized.parquet (Samara & Harry, 2026)
import numpy as np
import pandas as pd

d = pd.read_parquet("nhanes_harmonized.parquet")
d = d[d.Age >= 20]
for v in ("SBP", "DBP"):                       # mean of up to three readings
    r = d[[f"{v}_Reading_{i}" for i in (1, 2, 3)]]
    d[v] = (r.where(r > 1) if v == "DBP" else r).mean(axis=1)      # a diastolic zero is no reading
takes = d.Raw_BPQ050A.eq(1) | d.Raw_BPQ150.eq(1)
no = d.Raw_BPQ020.eq(2) | d.Raw_BPQ040A.eq(2) | d.Raw_BPQ050A.eq(2) | d.Raw_BPQ150.eq(2)
d["medicine"] = np.where(takes, 1, np.where(no, 0, np.nan))
high = takes | (d.SBP >= 130) | (d.DBP >= 80)
# the weights of 2015-2016 and of 2017-March 2020 are multiplied by 2/5.2 and 3.2/5.2 and pooled;
# income, schooling, body mass index and waist: gaps filled with the median of 2015-2020
