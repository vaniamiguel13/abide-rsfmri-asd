# Project guide (for people and LLMs picking up this repository)

Read this first. It explains what the project is, how the code is organised, how experiments are
named and run, what has been found so far, and the rules that must not be broken.

## 1. Goal

Classify **autism spectrum disorder (ASD) vs typically developing controls (TDC)** from resting-state
fMRI in **ABIDE I + ABIDE II**, restricted to **participants under 18**, and measure honestly how well
the classifiers **generalise to unseen sites and to another cohort**. The target paper reports a
pre-specified reference model, improvements obtained by late fusion of several feature sets, and
analyses of where and why the models fail.

Research use only; not a diagnostic tool.

## 2. Data (never in this repository)

- **Source:** ABIDE I and ABIDE II, preprocessed with C-PAC; ROI time series extracted by
  `scripts/abide_extract_ts.py` into one `per_scan/sub-*.npz` per scan (series for several atlases, TR,
  motion summaries, empty-ROI counts).
- **Analysis machine:** server `scorpion` (IST/ISR). Time series under `/data/datasets/vmiguel/`
  (`abide_ts_v2`, `abide2_ts_v2`, and `abide_ts_difumo`, `abide2_ts_difumo` for DiFuMo); participants
  tables `~/Desktop/ABIDE/participants.tsv` (ABIDE I) and `/data/datasets/vmiguel/ABIDE2/participants_merged.tsv`.
- **Under-18 sample:** every analysis passes `--exclude-sessions /data/datasets/vmiguel/regqc_lists/over18.txt`
  (sessions of participants aged 18 or over; kept with the registration-QC lists). Run ids therefore contain
  `over18` = "over-18 list excluded", i.e. the under-18 sample.
- **QC in the loader** (`ingestion_abide.py`): no empty ROIs, mean FD (Jenkinson) <= 0.55 mm, >= 100 volumes.
- **Sizes (under 18, Schaefer200+Tian32):** pooled CV 1414 sessions; leave-site-out 1402 sessions,
  28 sites (16 ABIDE I, 12 ABIDE II; ABIDE II site names are prefixed `II-`); external ABIDE I -> II test
  788 sessions / 632 subjects. No subject id is shared between ABIDE I and II.
- **Site variable:** column `scanner_manufacturer` holds the acquisition site (historical name).
- TRs: ABIDE I 1.5-3.0 s; every ABIDE II TR in the sample (2.0, 2.5, 3.0 s) also occurs in ABIDE I.

## 3. Code layout

```
src/abidefc/            the package (import with sys.path pointing at src/, see tests/conftest.py)
  ingestion_abide.py    build the manifest + load series; pools cohorts (--cohorts ABIDE-I ABIDE-II)
  ingestion.py          Dataset container (manifest DataFrame + list of ROI x time arrays)
  roi_extract.py        extraction from C-PAC MNI outputs: atlases, band-pass 0.01-0.1 Hz, DiFuMo maps
  features.py           feature blocks, built from a spec string by make_features()
  evaluation.py         models (make_model), CV / leave-site-out / external test, metrics, permutation
  labels.py             task asd_vs_tdc (ASD = positive class)
  run_metadata.py       commit, versions and command stored with every run
scripts/                one entry point per analysis (see section 7)
tests/                  synthetic-data tests (pytest); tests/run_mil_selfcheck.py for the torch MIL
reports/                aggregate outputs only (metrics.json, run_metadata.json, summaries, figures)
data/                   git-ignored; on scorpion a symlink to the per-session predictions
```

### Feature spec (`--features`, joined with `+`)

| token | meaning |
|---|---|
| `tangent` | tangent-space FC (nilearn `ConnectivityMeasure(kind="tangent")`, reference = training geometric mean; vectorised lower triangle) |
| `rtangent` | tangent space re-centred per site (each site's own geometric mean; unseen sites use their own batch mean); `rtangent<lam>` shrinks each site mean toward the global one, w = n/(n+lam) |
| `pcorroas` | partial correlation from OAS covariances, Fisher z |
| `fc` | correlation FC |
| `confounds` | age, sex, site (one-hot), mean FD (Power) |
| `tangentnode`, `tangentnet` | node strength / network-pair summaries of the tangent matrix |
| `wbag` | bags of sliding-window tangent vectors (60 s windows, 30 s step, PCA 128) for the MIL models |
| `leidaK`, `leidaA-B` | LEiDA fractional occupancy (K states or a range of K) |
| others | `lag1a`, `plv`, `phasei`, `alff`, `antiph`, `lev`, `tangent_s4/s5`, `gmvol`, `bjemb` (Brain-JEPA), `leidavox`, `csfcpl`, `fiq` |
| prefixes | `combat:` (ComBat inside folds), `norm:` (normative deviation), `fdres:` (motion residualisation), `vent:` / `csfx:` (CSF regressors) |

### Models (`--model`)

`logreg` (L2 logistic regression, balanced, inner grid over C; **the reference**), `enet`, `enetgrid`,
`pcaenet`, `svm`, `mlp`, `rf`, `lowrank`, `proto`, `signlr`, `logregsite`, `logregsw` (ridge with 1/n-per-site
sample weights), `milattn` / `milmean` (gated-attention or mean-pool multiple-instance learning over `wbag`),
`bnt` / `bntvrex` / `bnt2` / `bnt2vrex` (light Brain Network Transformer on the tangent matrix; `vrex` adds the
V-REx variance-of-site-risks penalty; `bnt2` = attention readout + site-balanced minibatches + DropEdge).
Torch models need the `brainjepa` conda env on scorpion; on GPU, `source ~/nvidia-user/env.sh` first (see 9).

### Evaluation modes (`scripts/run_experiment.py`)

- default: **5-fold x `--repeats`** `StratifiedGroupKFold`, grouped by subject;
- `--leave-scanner-out`: additionally leave-one-site-out (`lso_predictions.csv`); report the **mean per-site AUC**;
- `--external-test ABIDE-II`: train on all other cohorts, test once on ABIDE II (and `ABIDE-I` for the reverse);
- `--pseudo-label F`: one cross-fitted self-training round on the external test set.
- `ABIDEFC_FEATURE_CACHE=<dir>`: cache each fold's fitted features (float32) so several models on the same
  feature spec pay for them once (used by `scripts/bnt_u18.sh`; clear the cache if the data change).

### Outputs and run ids

`reports/runs/<run_id>/metrics.json` + `run_metadata.json` (committed) and
`data/derived/runs/<run_id>/predictions.csv` / `lso_predictions.csv` (per session, never committed).
The run id is `<UTC stamp>_abide_<cohorts>_[ext-<cohort>_]<atlas>_over18_asd_vs_tdc_<features>_<model>_bp_<tag>`.
Fusion scripts find runs by glob on this id (the latest matching run wins). Main tags: `u18` (reference),
`u18atl` (other atlases), `u18rt` (re-centred), `u18milattn` / `u18milmean` / `u18milattn10` (MIL),
`u18enet`, `u18svm`, `u18pl25` / `u18pl40` (pseudo-labels), `u18sp` (site projection), `u18sw` (site weights),
`u18bnt*` (BNT, CV 5x2), `u18sb` (sub-bands), `u18logregvrex*` (linear V-REx), `u18rs` (shrunk re-centring), `u18pc` (OAS partial correlation), `u18r2` (reference on the same 2 CV repeats as smoke runs).

## 4. Validation protocol and decision rule

- Reference (fixed in advance): ridge `logreg` on `tangent+confounds`, Schaefer200+Tian32, under 18.
- Three views of performance: pooled CV (5x10), leave-site-out mean per-site AUC, external ABIDE I -> II.
- Pre-fixed improvement rule: a candidate counts only if **CV >= 0.799 and LSO >= 0.774**; the external
  test is then compared with the reference by paired DeLong test and a site-stratified subject bootstrap
  (`scripts/compare_auc.py`).
- Late fusion = **equal-weight mean of probabilities** (no tuned weights). Fusions are chosen by
  `scripts/select_fusion.py` from internal validation only (best LSO, then CV), never by the external test.

## 5. Results so far (under 18; AUC)

| model | CV | LSO per site | external I->II |
|---|---|---|---|
| **reference** ridge S200+Tian32 | 0.794 | 0.784 | 0.749 |
| ridge Schaefer400+Tian32 | — | — | 0.754 |
| ridge DiFuMo-256 | 0.768 | 0.725 | 0.742 |
| ridge, per-site re-centred tangent | 0.789 | 0.795 | 0.739 |
| elastic net (alone) | 0.794 | 0.793 | 0.708 |
| MIL attention (alone, CV 5x10) / MIL mean (CV 5x2) | 0.753 / 0.753 | 0.714 / 0.723 | 0.721 / 0.722 |
| fusion S200+S400+DiFuMo | 0.797 | 0.794 | 0.762 |
| fusion + re-centred (4-way) | 0.801 | 0.808 | 0.762 (p 0.010) |
| **fusion 4-way + MIL attention** | **0.803** | **0.815** | **0.767** (+0.018, DeLong p 0.001) |

- **Fusion selection without the external test** (`select_fusion.py`, all 262,143 subsets of 18 models):
  the winner (8 models) has LSO 0.822 / CV 0.808 / external 0.766 (p 0.002); the top 25 subsets all give
  external 0.764-0.768; the median over all subsets is 0.760. The gain is a property of fusing
  complementary feature sets, not of one cherry-picked combination.
- **Multiple comparisons:** Holm over the ~20 logged external comparisons keeps 4-way + MIL significant
  (~0.02) but not the 4-way fusion (~0.17).
- **Attention vs mean pooling in MIL:** no difference, i.e. no evidence that particular time windows carry
  extra information; MIL helps only as a complementary view in the fusion.
- **TR:** per-site AUC is unrelated to TR (Spearman rho ~0 in both the external and leave-site-out tests;
  `reports/tr_effect/summary.txt`).
- **Conformal / selective prediction** (`reports/conformal_u18/summary.txt`): external, alpha 0.1, coverage
  0.897; keeping the 25% most confident cases gives AUC ~0.83. Coverage fails at several small sites in
  leave-site-out.
- **Did not help:** pseudo-labelling (external 0.742-0.743), network-pair features (`tangentnet`, external
  0.612), elastic net alone on the external test. Other explorations (ComBat, GSR, CSF regressors, LEiDA,
  Brain-JEPA, SVM, MLP, low-rank, prototypes, IQ- and motion-matched subsamples) are recorded in
  `reports/runs/*/metrics.json`; check those files rather than assuming a result.
- **Reverse external test ABIDE II -> I** (`reports/external_II_to_I/summary.txt`; training on ABIDE II only,
  12 sites; test 626 ABIDE I sessions): reference 0.724; S400 0.711; DiFuMo 0.685; per-site re-centred
  tangent **0.760** (+0.036, p 0.013); MIL attention 0.715; fusion 3-way 0.714, 4-way 0.733, 4-way + MIL
  **0.739** (+0.015, p 0.054). Re-centring helps in this direction and hurts in I -> II (-0.010); the
  4-way + MIL fusion is the only option above the reference in both directions.
- **Fusion averaging mode** (`reports/fusion_selection/`): mean probability, mean rank and mean
  standardised logit give the same picture (4-way + MIL external 0.767 in all three); probability
  averaging has the best LSO and is kept.
- **Calibration** (`reports/calibration/`): the ridge reference is over-confident (slope 0.54 CV, 0.34 LSO,
  0.74 external); the 4-way + MIL fusion is well calibrated internally (slope 1.1 CV, 1.0 LSO) and
  under-confident externally (1.58). All models over-predict ASD at unseen sites (calibration-in-the-large
  < 0), driven by site differences in ASD prevalence (e.g. KKI 25%, NYU 60%).

- **Site-disjoint external test** (`reports/external_site_disjoint/summary.txt`,
  `scripts/external_site_disjoint.sh`): test sites whose institution has no session in the training data used.
  I->II new sites (8, incl. OHSU, 392 sessions): fusion 4-way + MIL **0.778** vs S200 0.754 (+0.024, p 0.002);
  shared 0.761 vs 0.747 (n.s.). II->I new sites (8, 238 sessions): **0.703** vs 0.661 (+0.042, p 0.005); shared
  0.770 vs 0.768. The fusion gain is significant only on new sites. Post-hoc; sites also differ in age/size.
- **Site-invariant projection** (`siteproj:`, `reports/siteproj/summary.txt`): no effect (CV 0.794, LSO 0.789,
  external 0.749).
- **Brain Network Transformer** (`reports/bnt/summary.txt`, CV 5x2 + LSO, GPU): bnt CV 0.689 / LSO per site 0.655;
  **bntvrex 0.729 / 0.719** (V-REx +0.04); bnt2 0.630 / 0.608; bnt2vrex 0.662 / 0.624; ridge on the same repeats
  0.779 / 0.784. Adding bntvrex to 4-way + MIL lowers LSO (0.815 -> 0.812); not a fusion candidate.
- **Site-balanced weights** (`logregsw`, `reports/site_weights/summary.txt`): no effect (CV 0.797, LSO 0.781,
  external 0.748). **Linear V-REx** (`logregvrex1/10/100`, `reports/logregvrex/summary.txt`, CV 5x2 + LSO): LSO
  per site 0.785-0.787 vs 0.784, CV 0.771-0.773 vs 0.779; no gain. Site-correction ideas look exhausted.
- **Brain-JEPA** (Nov 2026, frozen embeddings and fine-tuning, `~/bjft_chain.log` on scorpion): chance level
  (embeddings 0.52; fine-tune CV ~0.53, external 0.49). Dropped.
- **Literature positioning** (`docs/literature/`): of ~195 coded ABIDE ASD classification studies (PubMed +
  ML venues), ~66% of those with a stated protocol use site-mixed CV, ~26% leave-site-out, ~13% external data;
  >=85% accuracy/AUC essentially only under site-mixed, single-site or leaky protocols. No rs-fMRI study found
  that tests ABIDE I->II and II->I, and no I->II study reports site-disjoint testing ("to our knowledge";
  searches documented there). Our 0.767 external is close to Khosla 2019 (~0.77, overlapping sites), so the
  claim is the protocol (bidirectional, site-disjoint, pre-fixed selection), not the best number.

## 6. Rules

1. **Never commit data**: images, time series, participants/phenotypic tables, per-session predictions,
   subject/session id lists. `.gitignore` blocks `data/`, `predictions*.csv` and imaging formats; check
   `git status` before every commit anyway. Commit aggregate summaries only.
2. Every new result must be traceable: run it through `run_experiment.py` (or a script that writes its
   command and inputs next to the output).
3. Do not choose models, fusions or thresholds by looking at the external test. Use CV/LSO.
4. Report all comparisons that were made (multiplicity), not only the best one.
5. The server is shared: wrap heavy jobs in
   `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=800% nice -n 5`,
   set `OMP_NUM_THREADS`, and use `--jobs` / `--threads-per-job`; the Schaefer400 external run needs
   `--jobs 1` to stay under 24 GB. Do not bypass the OOM killer.
6. Every citation must be checked on PubMed or Crossref before use.

## 7. Scripts by purpose

- **Extraction / atlases:** `abide_extract_ts.py`, `abide_add_atlas.py`, `build_cerebellum_atlas.py`,
  `build_brainjepa_atlas.py`, `registration_qc.py`.
- **Main experiments:** `run_experiment.py`, `summarize_runs.py`, `compare_runs.py`, `learning_curve.py`.
- **Fusion and comparison:** `ensemble_predictions.py`, `ensemble_runs.py`, `compare_auc.py`, `select_fusion.py`.
- **Generalisation analyses:** `abide_more_data.py`, `abide_external_age_bands.py`,
  `abide_external_age_matched.py`, `abide_site_outliers.py`, `abide_site_descriptive.py`, `abide_tr_effect.py`,
  `abide_roc_u18.py`.
- **Confounding / sample checks:** `abide_iq_match.py`, `motion_match.py`, `abide_dx_recorded_exclude.py`,
  `abide1_dsm_check.py`.
- **Interpretation:** `coef_stability.py` (edge and network stability of ridge weights), `abide_fc_patterns.py`,
  `abide_fc_counterfactuals.py`, `abide_fc_severity_regression.py`, `abide_severity_errors.py`,
  `abide1_severity_errors.py`.
- **Uncertainty:** `conformal_by_site.py`.
- **Other feature families:** `leida_voxel_fo.py`, `csf_inflow_coupling.py`, `csf_group_test.py`,
  `csf_fold_rois.py`, `abide_struct_gm.py`, `brainjepa_embed.py`, `brainjepa_finetune.py`,
  `brainjepa_folds.py`, `abide_mil_attention.py`.

## 8. Reproducing the core numbers (on scorpion)

```bash
B="--abide-dir /data/datasets/vmiguel/abide_ts_v2 /data/datasets/vmiguel/abide2_ts_v2 \
   --abide-participants ~/Desktop/ABIDE/participants.tsv /data/datasets/vmiguel/ABIDE2/participants_merged.tsv \
   --cohorts ABIDE-I ABIDE-II --exclude-sessions /data/datasets/vmiguel/regqc_lists/over18.txt"
python scripts/run_experiment.py $B --atlas schaefer200tian32 --features tangent+confounds --model logreg \
    --tag u18 --repeats 10 --leave-scanner-out          # CV + LSO
python scripts/run_experiment.py $B --atlas schaefer200tian32 --features tangent+confounds --model logreg \
    --tag u18 --repeats 10 --external-test ABIDE-II     # external I -> II
python scripts/compare_auc.py "*ext-ABIDE-II_schaefer200tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18" \
    "<other run globs>" --fuse 0+1+2
python scripts/select_fusion.py <run-id cores> --top 25
```

Tests: `pytest -q` (adni3val env, no torch) and `python tests/run_mil_selfcheck.py` (brainjepa env).

## 9. History and open items

**State on 11 Dec 2026 (handover):** nothing is running on scorpion. The experimental phase is closed:
the fusion pool is frozen, the Holm table is done and the main model is decided (4-way+MIL, see below).
Next work is writing the paper; new experiments should only answer reviewer-type questions, and any new
external test must be added to `scripts/holm_external.py` and reported as post hoc.

- The code was extracted from a multi-dataset repository (`adni3-rsfmri-validation`, ADNI3 + ABIDE); the
  package was renamed `adni3val` -> `abidefc`. Some `run_metadata.json` files and summaries still show the
  old repository path, and the C-PAC output folder on disk is named `pipeline_cpac-adni-...`.
- Done (see section 5): MIL attention CV 5x10; reverse external test; site projection; site-disjoint external
  test; BNT; Brain-JEPA; literature review; site weights; linear V-REx; sub-bands; shrunk re-centring;
  OAS partial correlation; frozen fusion selection; Holm table; age test.
- Sub-band views (slow-4/slow-5, `u18sb`): below the full band on every protocol and no gain in fusion
  (`reports/subbands/summary.txt`); not in the fusion pool.
- Shrunk re-centring (`rtangent<lam>`, `u18rs`): +0.01 per-site LSO, -0.008 CV, no external gain
  (`reports/rtangent_shrink/summary.txt`).
- OAS partial correlation on S400 (`pcorroas`, `u18pc`): below tangent on every protocol, no fusion gain
  (`reports/pcorr_oas/summary.txt`).
- Fusion pool FROZEN (24 models) and Holm table done: `reports/fusion_selection_frozen/summary.txt`,
  `reports/holm_external/`. Selected (prob) LSO 0.824 / CV 0.809 / I->II 0.766 (Holm 0.011) / II->I 0.732
  (n.s.); pre-specified 4-way+MIL I->II 0.767 (Holm 0.004) / II->I 0.739 (Holm 0.11).
- DECISION (11 Dec 2026, user): the paper's main model is the pre-specified 4-way+MIL fusion (S200 + S400 +
  DiFuMo + re-centred tangent + MIL attention, equal-weight mean probability). The LSO-selected fusion is a
  secondary analysis, reported with its weaker II->I transfer.
- Age: AUC does not depend on age within sites (`scripts/age_auc_test.py`, `reports/age_auc/summary.txt`,
  within-site permutation of subject ages); a 13-15 y advantage is a post hoc trend only.
- Learning curve (`reports/learning_curve_u18/summary.txt`): CV AUC flat from ~750 to ~1000 under-18 subjects;
  adding the 437 adult sessions to training hurts slightly. More same-kind data is not the lever.
- Learned per-session weights (`logreglw`, `u18lw`, after Barata et al. 2021): no gain on any protocol
  (`reports/learned_weights/summary.txt`).
- Barata-inspired analyses (17-18 Dec 2026), all post hoc, none changes the main model:
  site-shortcut diagnostic (`reports/site_bias/`, no shortcut); few-label site adaptation (`reports/site_adaptation/`,
  no gain); test-time T/R selection (`reports/test_time_selection/`, no gain; rtangent helps pooled, not within
  site); selective prediction and prototypes (`reports/prototypes_selective/`, abstention helps, prototypes weak);
  abstention profile (`reports/abstain_profile/`, high-FIQ ASD and motion).
- Motion check (`reports/motion_check/summary.txt`): FD covariate unused; regressing FD out of the connectivity
  costs 0.02-0.03 AUC (conservative bound). Report both numbers. 4-way+MIL without FD is unchanged
  (CV 0.805, LSO 0.793 pooled / 0.804 per-site, I->II 0.767, II->I 0.740). With all ridge members fdres
  (worst case, `scripts/fdres4_u18.sh`): CV 0.797, LSO 0.787 / 0.797, I->II 0.750, II->I 0.723.
- Clean-label training (`reports/clean_labels/summary.txt`, ADOS CSS >= 6 / SRS <= P90, tested on everyone):
  no consistent gain over random subsets of the same size; label ambiguity is not the bottleneck.
- Clinical evaluation (`scripts/clinical_eval.py`, `reports/clinical_eval/summary.txt`, post hoc): AUC transfers but
  the p >= 0.5 operating point does not (sens/spec LSO 0.77/0.68, I->II 0.62/0.76, II->I 0.87/0.43); not usable for
  screening; abstention helps except the II->I specificity; lower sensitivity in girls; controls are not referred children.
- Local threshold (`scripts/local_threshold.py`, `reports/local_threshold/summary.txt`, post hoc): 20 diagnosed local
  cases reduce the sens/spec imbalance (II->I |sens-spec| 0.57 -> 0.30) without retraining; 40 adds little; not fully solved.
- Threshold drift (`reports/threshold_drift/summary.txt`, post hoc): the drift is in the connectivity (site one-hot and
  covariates contribute ~0). Few-local-subject corrections do not help on all 28 LSO sites. Re-centring every member
  fails the LSO AUC rule (0.768); re-centred S200 alone with a threshold from other sites balances sens/spec (0.70/0.73)
  at per-site AUC 0.795. Tested once externally with a leak-free threshold (LSO inside the training cohort; not
  blind for AUC): per-site min(sens, spec) beats the fusion at the same rule by +0.10 (I->II) and +0.14 (II->I), CIs > 0.
  The fusion stays the main model. Sex (clinical_eval/sex_test.txt): girls get a lower score, not worse discrimination.
- Scan duration (descriptive, not committed as a script): all u18 scans are 5-10 min (median 6); >= 8 min
  are almost all ABIDE I (UM_1/2, MAX_MUN, USM, STANFORD). AUC by duration follows site, not length
  (longest scans, UM/USM, are among the hardest). A clean test would truncate every scan to 5 min.
- Paper to-dos: report LSO both pooled and per-site mean for every model; report the full and the
  site-disjoint external tests (from `reports/holm_external/holm_external.csv`, with primary and all-test
  Holm columns; say the family was fixed in-session, not formally pre-registered); state that the
  LSO-selected fusion transfers worse II->I; report the strict site-disjoint sensitivity. Done: Holm set
  including the post hoc tests; institution matching checked (KUL/TCD confirmed; ONRC and ETHZ borderline, strict
  definition gives the same result, `reports/external_site_disjoint/summary.txt`).
- Infrastructure (scorpion): rebooted 15 Dec 2026; driver 580.196.07 works natively on both GPUs (checked
  17 Dec, torch 2.11 cu128). The old `~/nvidia-user/env.sh` workaround must NOT be sourced any more. GPU 0 is
  often used by others: use `CUDA_VISIBLE_DEVICES=1`. systemd-oomd kills
  scopes under server-wide memory pressure: keep <= 3-4 workers and MemoryMax 20-24G per run.
- Ideas not yet tried: site counterfactual augmentation; graph neural networks with interventional
  training across sites.
