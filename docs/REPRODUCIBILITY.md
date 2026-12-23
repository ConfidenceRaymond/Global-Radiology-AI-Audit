# Reproducibility

## FDA audit

- Input: `analysis/data/FDA_inventory_1295_eligible_1265.xlsx`, verified at load against its SHA-256 in `analysis/src/reviewed_input.py`. The loader also checks 1,295 unique inventory records, 1,265 confirmed-eligible submissions and decision years from 2001 to 2026.
- `analysis/run_notebook.py` executes all 73 code cells of `analysis/notebooks/fda_analysis.ipynb` and writes statistics, panel exports and a log. The released run is in `analysis/runs/release/` (`run_status.json` records zero cell errors).
- `analysis/run_corrections.py` refits the exploratory Firth models reported in eTable 3.
- `scripts/exhibits.py` builds the numbered figures in `figures/` from the released run. Set `AUDIT_RUN_DIR` to build from a fresh run.
- 1,262 submissions have GET scores; three have AI-specific score withholdings. All scored J1, J2 and J3 components sum to their J4 composite.
- The released statistics were produced with the package versions pinned in `requirements.txt`. Newer versions of pandas, statsmodels or matplotlib can shift model estimates in late decimal places and change figure rendering slightly.

## Public-dataset audit

- `datasets/compute_dataset_results.py` and `datasets/rep_score.py` read `datasets/dataset_extraction.csv` and reproduce every dataset figure in the manuscript, Table 1 and Appendix II.

## Indicators

Pillar 3 in Figure 7 and eTable 1 is 1 minus the share of submissions documenting four or more validation sites (1 − 167/1,265 = 0.868), so that every indicator points the same way (higher values mean larger gaps).
