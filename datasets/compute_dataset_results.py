"""Compute the public-dataset audit results for all 331 datasets from dataset_extraction.csv.

Coding rules (one reviewer, applied identically to every dataset):
- Age, sex, race or ethnicity: Reported when the documentation gives a summary, distribution, range or count;
  Removed when the authors state the field was removed at de-identification; otherwise Not reported
  (including an eligibility criterion only, or per-subject metadata without a summary).
- Countries: named countries of image origin. Single-country = exactly one named country and no multi-national
  statement; multi-national = two or more named countries or an explicit multi-national statement.
- Single institution: one named or counted contributing institution.
- Manufacturer named: at least one scanner manufacturer named. Vendor scope: Multi = two or more manufacturers
  named; Single = one; Unclear = named but scope not stated; Not recorded = none.
- Acquisition parameters: at least one quantitative parameter given (kVp, mA, slice thickness, field strength,
  TR/TE, pixel spacing, probe frequency).
- HHI: Herfindahl-Hirschman index over country mentions (each named country counted once per dataset; datasets
  with no named country excluded), on the 0-10,000 scale.
"""
import json, os
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
d = pd.read_csv("dataset_extraction.csv", dtype=str, keep_default_na=False)
yes = lambda c: d[c].eq("Yes")
n = len(d)
res = {"n": n}
for f, col in (("age", "Age"), ("sex", "Sex"), ("race", "Race or ethnicity")):
    vc = d[col].value_counts()
    res[f] = {"Reported": int(vc.get("Reported", 0)), "Omitted": int(vc.get("Not reported", 0)), "Removed": int(vc.get("Removed", 0))}
res["scope"] = {k: int(v) for k, v in d["Geographic scope"].value_counts().items()}
res["single_inst"] = int(yes("Single institution").sum())
cs = d["Countries named"]
allc = pd.Series([c for s in cs for c in s.split("; ") if c]).value_counts()
allc = allc.sort_index().sort_values(ascending=False, kind="stable")
us, cn, nc = cs.str.contains("United States"), cs.str.contains("China"), cs.eq("")
res.update(us=int(us.sum()), china=int(cn.sum()), country_nr=int(d["Geographic scope"].eq("Not reported").sum()),
           other_only=int((~us & ~cn & ~nc).sum()), no_named=int(nc.sum()), us_cn_both=int((us & cn).sum()),
           top_countries={k: int(v) for k, v in allc.head(12).items()},
           hhi=round(float(((allc / allc.sum()) ** 2).sum() * 10000)), n_countries=int(len(allc)),
           vend_disc=int(yes("Manufacturer named").sum()), vend_multi=int(d["Vendor scope"].eq("Multi").sum()),
           vend_single=int(d["Vendor scope"].eq("Single").sum()))
res["vend_unrec"] = n - res["vend_multi"] - res["vend_single"]
res.update(acq=int(yes("Acquisition parameters reported").sum()), bmi=int(yes("BMI reported").sum()))
json.dump({"all": res}, open("datasets_results.json", "w"), indent=1)
print(json.dumps(res))
