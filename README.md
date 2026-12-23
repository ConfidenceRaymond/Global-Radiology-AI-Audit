# Global Radiology AI Audit

Code, data, figures and tables for *From Regulatory Scale to Global Validity: Analysis of Generalizability Evidence and Representativeness for Global Radiology AI*: two cross-sectional document audits of the evidence behind radiology artificial intelligence (AI):

1. **FDA audit.** Public authorization documents for **1,265 FDA-authorized radiology AI submissions** with decisions from July 2001 to September 29, 2026 (FDA AI-enabled device list accessed December 14, 2026; list dated December 9, 2026).
2. **Public-dataset audit.** **331 open radiology datasets** identified in searches completed on December 14, 2026.

The study asks whether the public record lets clinicians and regulators outside the development setting judge whether a device or dataset will work in their own populations, on their own scanners and in their own health systems. The Generalizability Evidence Transparency (GET) score (0–15) measures how completely that evidence is documented. It does not measure clinical performance or patient risk.

> **Paper:** *From Regulatory Scale to Global Validity: Analysis of Generalizability Evidence and Representativeness for Global Radiology AI.* Manuscript under review. Please cite this repository using [`CITATION.cff`](CITATION.cff) until the article is published.

## Key results

| Measure | FDA submissions | Public datasets |
|---|---|---|
| Sample | 1,265 submissions (510(k) 98.8%) | 331 datasets |
| Age reported | 38.8% (validation) | 32.3% |
| Race or ethnicity reported | 12.8% (validation) | 7.3% |
| Scanner manufacturer named | 43.4% | 34.4% |
| Transparency summary | Mean GET 3.47 (SD 3.62); 67.4% low transparency | Mean representativeness score 8.0/25; 57.4% poor |

Full results are in [`tables/`](tables/) and [`figures/`](figures/).

## Repository structure

```
├── analysis/                 FDA audit
│   ├── data/                 Reviewed extraction workbook (1,295 inventory records; 1,265 analyzed)
│   ├── notebooks/            Analysis notebook
│   ├── src/                  Analysis modules (input checks, coding rules, models, plotting)
│   ├── runs/release/         Released run: statistics, panel exports, executed notebook, log
│   ├── run_notebook.py       Runs the notebook end to end
│   └── run_corrections.py    Refits the exploratory Firth models
├── datasets/                 Public-dataset audit
│   ├── dataset_extraction.csv    One row per dataset (DS001–DS331)
│   ├── excluded_records.csv      Records excluded at screening or verification (EX001–EX126)
│   ├── compute_dataset_results.py
│   └── rep_score.py              0–25 representativeness score
├── figures/                  Figures 1–7, eFigures 1–3 and Figure A2.1 (PNG, 300 dpi, and PDF)
├── tables/                   Table 1 and eTables 1–5 (CSV, Word and PDF)
├── scripts/exhibits.py       Builds the numbered figures and tables from the released run
└── docs/                     Figure and table guide, data dictionary, reproducibility notes
```

## Reproduce

Python 3.12 is recommended.

```sh
python -m pip install -r requirements.txt

# FDA audit
cd analysis
python run_notebook.py --workbook data/FDA_inventory_1295_eligible_1265.xlsx --output runs/reproduction
python run_corrections.py --workbook data/FDA_inventory_1295_eligible_1265.xlsx --output model_check
cd ..
python scripts/exhibits.py            # set AUDIT_RUN_DIR to use a fresh run

# Public-dataset audit
cd datasets
python compute_dataset_results.py     # reporting rates, geography, HHI
python rep_score.py                   # representativeness score
```

The workbook is checked against its SHA-256 at load. Exact numerical agreement with the released statistics requires the pinned package versions in `requirements.txt`. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Methods in brief

- **Design.** Two cross-sectional audits of public documents, reported with the STROBE checklist for cross-sectional studies adapted for document-level units (eTable 2).
- **Extraction.** A structured 40-field form (FDA) and a 20-variable form (datasets). Elicit produced a first pass; a single reviewer checked every field against the source documents and corrected each error. Fields are coded "NR" only when the information is absent from the public record.
- **GET score.** Geographic (0–5), demographic (0–5) and scanner (0–5) diversity components summed to 0–15, with low (0–5), moderate (6–10) and high (11–15) transparency bands.
- **Representativeness score.** Geography, demographics, scanner, labels and documentation, each 0–5, summed to 0–25 (poor 0–8, moderate 9–16, strong 17–25).
- **Statistics.** Wilson 95% confidence intervals; Herfindahl–Hirschman and Gini indices; exploratory Firth logistic regression with profile penalized-likelihood intervals.

## Data sources and limitations

FDA documents are public records retrieved from the FDA AI-enabled device list and the 510(k), De Novo and PMA databases. Dataset records describe public documentation only; no images or patient data are redistributed here. Both audits measure what is disclosed in public documents, not what was tested. Decisions in 2026 cover January to September 29 only.

## Citation

If you use this material, please cite it as described in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button). A DOI can be minted by archiving a release on Zenodo.

## License

Code is released under the [MIT License](LICENSE). Data, figures and tables are released under [CC BY 4.0](LICENSE-DATA.md).

## Contact

Confidence Raymond, Department of Biomedical Engineering and Montreal Neurological Institute, McGill University.
