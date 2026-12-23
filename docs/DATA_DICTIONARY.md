# Data dictionary

## Public-dataset audit: `datasets/dataset_extraction.csv`

One row per dataset (331 rows). One reviewer coded every field against the dataset's own documentation, with the same rules for all datasets.

| Column | Description |
|---|---|
| ID | Dataset identifier (DS001–DS331, alphabetical by dataset name). |
| Dataset | Dataset name as published. |
| Modality | Imaging modality. |
| Link | DOI or landing page of the dataset or its descriptor. |
| Countries named | Named countries of image origin, separated by semicolons. |
| Geographic scope | Single-country, Multi-national, Not reported or Unclassifiable (aggregates of earlier public sets with no stated origin). |
| Single institution | Yes when exactly one contributing institution is named or counted. |
| Two or more institutions | Yes when two or more contributing institutions are named or counted. |
| Age | Reported (summary, range, distribution or count), Not reported, or Removed (removed at de-identification). |
| Sex | As for Age. |
| Race or ethnicity | As for Age. |
| BMI reported | Yes when a BMI summary is given. |
| Per-subject demographic metadata | Yes when per-subject demographic fields are released with the data. |
| Manufacturer named | Yes when at least one scanner manufacturer is named. |
| Vendor scope | Multi (two or more manufacturers), Single (one), Unclear (named, scope not stated) or Not recorded. |
| Several unnamed devices | Yes when several acquisition devices are described without naming manufacturers. |
| Acquisition parameters reported | Yes when at least one quantitative acquisition parameter is given (kVp, mA, slice thickness, field strength, TR/TE, pixel spacing, probe frequency). |
| Label score (0-5) | Label-quality domain of the representativeness score (anchors in `rep_score.py`). |
| Label evidence | Text supporting the label score. |
| Descriptor (2 peer-reviewed, 1 preprint or challenge, 0 none) | Documentation domain component. |
| Persistent identifier | 1 when the dataset has a DOI or other persistent identifier. |
| Licence stated | 1 when a licence or data use agreement is stated. |
| Versioning or data dictionary | 1 when versioning, a changelog or a data dictionary is documented. |
| Country evidence | Source text for countries. |
| Institution evidence | Source text for institutions. |
| Vendor evidence | Source text for scanner manufacturers. |
| Acquisition evidence | Source text for acquisition parameters. |
| Venue | Publication venue of the descriptor. |
| Reviewer note | Reviewer note on the record. |

## Public-dataset audit: `datasets/excluded_records.csv`

One row per excluded record (126 rows): `ID` (EX001–EX126), `Dataset`, `Stage` (Screening or Verification), `Reason`, `Link`. Seven further records excluded at screening (three not publicly accessible, one synthetic-only, two below the size threshold, one withdrawn) were recorded as counts only.

## Outputs

| File | Content |
|---|---|
| `datasets_results.json` | Reporting rates, geographic scope, country counts, HHI and vendor counts |
| `datasets_rep_scores.csv` | Representativeness domain scores, total and band per dataset |
| `rep_results.json` | Representativeness summary (mean, SD, median, IQR, bands, domain means) |

## FDA audit: `analysis/data/FDA_inventory_1295_eligible_1265.xlsx`

| Sheet | Rows | Content |
|---|---|---|
| Inventory | 1,295 | All radiology records on the FDA AI-enabled device list, with eligibility disposition |
| AI-ML analysis | 1,280 | Records with an imaging AI/ML function (eligible plus unresolved) |
| Eligibility sensitivity | 1,265 | Confirmed-eligible submissions; the analysis sample |

Columns follow the 40-field extraction form in Appendix I of the supplement, prefixed by section letter:

| Prefix | Section |
|---|---|
| A | Device identification (submission number, device and company, decision date, clearance information) |
| B | Clinical application (body region and modality, task, target condition, company country) |
| C | Training data (description, source, size, countries, demographics) |
| D | Validation design (study design and size, number of sites, site detail) |
| E | Validation demographics (age, sex, race or ethnicity, BMI, disease prevalence) |
| F | Scanner and acquisition (manufacturers, models, protocols) |
| G | Comparator and reader study |
| H | Regulatory and post-market (predicate chain, PCCP, regulatory flags) |
| I | Algorithm (AI/ML method, input and output) |
| J | Generalizability scores: J1 geographic, J2 demographic, J3 scanner (0–5 each), J4 GET score (0–15) and `J4_GET_Band`, J5 key gaps |
| K | Document quality (Opaque, Sparse, Moderate, Rich) |

Additional columns: `Pathway` (510(k), De Novo, PMA, derived from the submission number), `Primary_Body_Region`, `Primary_Modality`, `*_Reported` flags, `D2_Sites_Numeric`, `F1_Manufacturer_Count`, `AI/ML cohort disposition` (Included, Retained (eligibility unresolved), Excluded by adjudication, Historical inventory), `Eligibility or validation note`, and `Score status` (Scored, Withheld, Not scored, Outside study window). `NR` means not reported in the public documentation.
