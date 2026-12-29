import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

d = pd.read_csv("adults.csv")
d["a"] = (d.age - 50) / 10
d = d[d.high.notna() & (d.weight > 0)]            # examined, with a reading
early, late = d[d.period != "2021-2023"], d[d.period == "2021-2023"]
f = ("high ~ (a + I(a**2) + I(a**3)) * female + bmi + I(bmi**2) + a:bmi"
     " + waist + diabetes + smoking + C(schooling) + income + income_known"
     " + regular_care + insured")

def gap(t, p, group):
    """Observed minus stated risk in a group, with design-based error."""
    w = t.weight * group
    g = (w * (t.high - p)).sum() / w.sum()
    z = (w * (t.high - p - g) / w.sum()).groupby([t.stratum, t.psu]).sum()
    k = z.groupby(level=0).transform("size")
    c = z - z.groupby(level=0).transform("mean")
    v = (k / (k - 1) * c ** 2).sum()
    return f"{100 * g:6.1f} ({100 * v ** 0.5:.1f})"

for name, form in (("without race", f), ("with race", f + " + race")):
    m = smf.glm(form, early, family=sm.families.Binomial(),
                freq_weights=early.weight / early.weight.mean()).fit()
    p = m.predict(late)
    print(name, "| area under the curve",
          round(roc_auc_score(late.high, p, sample_weight=late.weight), 3))
    print("  everyone", gap(late, p, 1))
    for r in ("White", "Black", "Asian", "Mexican American"):
        print(" ", r, gap(late, p, late.race == r))
    print("  never told", gap(late, p, late.told == 0))
