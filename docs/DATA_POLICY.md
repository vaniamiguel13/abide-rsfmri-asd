# Data policy

ABIDE I and ABIDE II data are obtained from the ABIDE / INDI distribution under its own terms of use and
are not redistributed here.

## What stays out of this repository

- images, C-PAC outputs, extracted time series (`per_scan/*.npz`), atlases;
- participants tables, phenotypic files and any per-session or per-subject table, including predictions
  and session or subject ID lists (e.g. exclusion lists).

`.gitignore` blocks `data/`, imaging formats, `clinical*.csv` and `predictions*.csv`. Per-session
predictions are written to `data/derived/runs/<run_id>/` on the analysis machine only.

## What may be committed

- code, tests on synthetic data, configuration and documentation;
- `reports/runs/<run_id>/metrics.json` and `run_metadata.json` (aggregate metrics, class counts, command);
- other aggregate summaries (per-site or per-network tables, figures without individual data points).

## Publications

Cite ABIDE I (doi:10.1038/mp.2013.78) and ABIDE II (doi:10.1038/sdata.2017.10) and follow the ABIDE
acknowledgement instructions.
