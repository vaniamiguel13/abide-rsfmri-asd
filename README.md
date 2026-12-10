# ABIDE rs-fMRI: ASD vs TDC classification and cross-site generalisation

Code for classifying autism spectrum disorder (ASD) vs typically developing controls (TDC) from
resting-state fMRI in ABIDE I and ABIDE II (participants under 18), and for testing how the
classifiers generalise to unseen sites and to a different cohort.

> Research use only. Not a diagnostic tool.

**New to the project (person or LLM)? Start with [PROJECT_GUIDE.md](PROJECT_GUIDE.md).**

## Validation protocol

- **Cross-validation:** 5-fold x 10 repeats, stratified and grouped by subject (ABIDE I+II pooled).
- **Leave-site-out:** each of the 28 sites is held out in turn; mean per-site AUC.
- **External test:** train on ABIDE I, test once on ABIDE II (and the reverse, II -> I).
- Paired comparisons with DeLong tests and a site-stratified subject bootstrap.

## Layout

```
src/abidefc/
  ingestion_abide.py   per-scan time series + participants tables, QC, cohort pooling
  roi_extract.py       ROI time-series extraction from C-PAC MNI outputs (atlases incl. DiFuMo)
  features.py          FC, tangent space, per-site re-centred tangent, LEiDA, window bags (MIL), confounds
  evaluation.py        subject-grouped CV, leave-site-out, external test, models (ridge, elastic net,
                       SVM, low-rank, attention MIL, ...), pseudo-labelling
  labels.py            task definition (asd_vs_tdc)
  run_metadata.py      traceability record (commit, versions, command)
scripts/
  abide_extract_ts.py      C-PAC outputs -> per-scan ROI series
  run_experiment.py        one experiment -> reports/runs/<run_id>/
  ensemble_predictions.py  late fusion (mean probability) of runs
  compare_auc.py           paired DeLong / bootstrap comparison on the external test
  select_fusion.py         fusion chosen by leave-site-out then CV, before looking at the external test
  conformal_by_site.py     split conformal and selective prediction by site
  coef_stability.py        edge and network stability of the ridge weights
  abide_tr_effect.py       per-site AUC vs repetition time
  abide_*.py               cohort descriptives, matching, sensitivity analyses
tests/                     synthetic-data tests
reports/                   aggregate metrics only (no per-subject data)
```

## Quick start

```bash
pip install -e .[dev]            # plus nilearn, nibabel, joblib, threadpoolctl; torch for the MIL models
pytest -q
python scripts/run_experiment.py --abide-dir DIR_I DIR_II --abide-participants TSV_I TSV_II \
    --cohorts ABIDE-I ABIDE-II --atlas schaefer200tian32 --features tangent+confounds --model logreg \
    --exclude-sessions over18.txt --leave-scanner-out
python scripts/run_experiment.py ... --external-test ABIDE-II
```

Per-session predictions go to `data/derived/runs/<run_id>/` (git-ignored); aggregate metrics and run
metadata to `reports/runs/<run_id>/`.

## Data

ABIDE data are not included. See [docs/DATA_POLICY.md](docs/DATA_POLICY.md).

## References

- Di Martino A, et al. The autism brain imaging data exchange: towards a large-scale evaluation of the
  intrinsic brain architecture in autism. *Mol Psychiatry* 2014;19:659-667. doi:10.1038/mp.2013.78
- Di Martino A, et al. Enhancing studies of the connectome in autism using the autism brain imaging data
  exchange II. *Sci Data* 2017;4:170010. doi:10.1038/sdata.2017.10
