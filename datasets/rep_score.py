"""Dataset representativeness score (0-25): five domains scored 0-5, applied identically to all datasets.

Geographic breadth: 0 single institution or origin not stated; 1 one country, institutions not stated;
  2 one country, two or more institutions; 3 several countries on one continent; 4 two continents; 5 three or more.
Demographic reporting: one point each for age, sex and race or ethnicity reported as a summary; one for BMI;
  one for per-subject demographic metadata released with the data. Capped at 5.
Scanner reporting: 0 no manufacturer and no acquisition parameter; 1 acquisition parameters only or several
  unnamed devices; 2 one manufacturer named; 3 one manufacturer plus parameters; 4 two or more manufacturers
  named; 5 two or more manufacturers plus parameters. Vendor scope 'Unclear' (named, scope not stated) scores as one.
Label quality (coded by the reviewer, column 'Label score (0-5)'): 0 no image-level labels; 1 automated,
  report- or record-derived, or annotator not stated; 2 one expert, unspecified experts, or model output
  corrected by experts; 3 two or more annotators, second-expert verification, or pathology labels;
  4 consensus, adjudication or reported agreement; 5 level 4 plus pathology, biopsy or follow-up confirmation.
Documentation: two points for a peer-reviewed descriptor (one for a preprint or challenge paper); one for a
  persistent identifier; one for a stated licence; one for versioning, a changelog or a data dictionary.
Bands: 0-8 poor, 9-16 moderate, 17-25 strong.
"""
import json, os
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
CONT = {"United States": "NA", "Canada": "NA", "Mexico": "NA", "Brazil": "SA", "Chile": "SA", "Colombia": "SA", "Argentina": "SA",
        "Peru": "SA", "Paraguay": "SA", "China": "AS", "India": "AS", "Japan": "AS", "South Korea": "AS", "Vietnam": "AS",
        "Pakistan": "AS", "Bangladesh": "AS", "Iran": "AS", "Singapore": "AS", "Saudi Arabia": "AS", "Taiwan": "AS",
        "Thailand": "AS", "Malaysia": "AS", "Indonesia": "AS", "Nepal": "AS", "Sri Lanka": "AS", "Iraq": "AS", "Lebanon": "AS",
        "Jordan": "AS", "Israel": "AS", "United Arab Emirates": "AS", "Qatar": "AS", "Philippines": "AS", "Kazakhstan": "AS",
        "Uzbekistan": "AS", "Turkey": "EU", "Cyprus": "EU", "Russia": "EU",
        "Egypt": "AF", "Nigeria": "AF", "Uganda": "AF", "Tunisia": "AF", "Ethiopia": "AF", "Kenya": "AF", "South Africa": "AF",
        "Ghana": "AF", "Rwanda": "AF", "Morocco": "AF", "Malawi": "AF", "Zambia": "AF", "Tanzania": "AF", "Cameroon": "AF",
        "Senegal": "AF", "Botswana": "AF", "Algeria": "AF", "Australia": "OC", "New Zealand": "OC"}
d = pd.read_csv("dataset_extraction.csv", dtype=str, keep_default_na=False)
Y = lambda v: v == "Yes"


def geo(r):
    cs = [c for c in r["Countries named"].split("; ") if c]
    if r["Geographic scope"] == "Multi-national" or len(cs) >= 2:
        k = len({CONT.get(c, "EU") for c in cs})
        return 5 if k >= 3 else (4 if k == 2 else 3)
    if len(cs) == 1:
        if Y(r["Single institution"]): return 0
        return 2 if Y(r["Two or more institutions"]) else 1
    return 0


def demo(r):
    s = sum(r[c] == "Reported" for c in ("Age", "Sex", "Race or ethnicity"))
    return min(5, s + Y(r["BMI reported"]) + Y(r["Per-subject demographic metadata"]))


def scanner(r):
    acq, vs = Y(r["Acquisition parameters reported"]), r["Vendor scope"]
    if vs == "Multi": return 5 if acq else 4
    if vs in ("Single", "Unclear"): return 3 if acq else 2
    return 1 if (acq or Y(r["Several unnamed devices"])) else 0


rows = []
for _, r in d.iterrows():
    doc = min(5, sum(int(r[c]) for c in ("Descriptor (2 peer-reviewed, 1 preprint or challenge, 0 none)", "Persistent identifier",
                                          "Licence stated", "Versioning or data dictionary")))
    g, dm, sc, lab = geo(r), demo(r), scanner(r), int(r["Label score (0-5)"])
    t = g + dm + sc + lab + doc
    rows.append(dict(ID=r.ID, Dataset=r.Dataset, geo=g, demo=dm, scanner=sc, labels=lab, docs=doc, total=t,
                     band="poor" if t <= 8 else ("moderate" if t <= 16 else "strong")))
S = pd.DataFrame(rows)
S.to_csv("datasets_rep_scores.csv", index=False)
res = dict(n=len(S), mean=float(S.total.mean()), sd=float(S.total.std()), median=float(S.total.median()),
           q1=float(S.total.quantile(.25)), q3=float(S.total.quantile(.75)),
           poor=int((S.band == "poor").sum()), moderate=int((S.band == "moderate").sum()), strong=int((S.band == "strong").sum()),
           dom={k: float(S[k].mean()) for k in ("geo", "demo", "scanner", "labels", "docs")})
json.dump(res, open("rep_results.json", "w"), indent=1)
print(json.dumps(res))
