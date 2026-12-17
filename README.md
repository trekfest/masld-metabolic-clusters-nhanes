# Metabolic clusters and fibrosis risk in MASLD (NHANES 2021-2023)

Code to reproduce the analysis in the paper:

**Data-Driven Identification of Metabolic Clusters and Their Association with Fibrosis Risk in Metabolic Dysfunction-Associated Steatotic Liver Disease**

The study uses public NHANES data from August 2021 to August 2023. Adults with steatosis on transient elastography and at least one cardiometabolic risk factor were grouped with k-means on routine metabolic measurements. The clusters were then compared on liver stiffness and liver-related blood tests, which were not used to form them. The main analysis found four clusters of 420, 364, 251 and 47 participants.

The code here downloads the raw files from the CDC website and rebuilds every number, table and figure of the paper from them. It reproduces the published analysis and adds nothing new.

## Data

All data are public NHANES files. Nothing participant-level is stored in this repository except the list of 11 excluded participant numbers explained below. The download step fetches these 22 files from `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/` into `data/raw/`:

DEMO_L, BMX_L, LUX_L, HDL_L, TRIGLY_L, TCHOL_L, GHB_L, GLU_L, INS_L, BIOPRO_L, CBC_L, FERTIN_L, BPXO_L, HEPBD_L, HEPC_L, ALQ_L, DIQ_L, BPQ_L, FASTQX_L, RXQ_RX_L, HSCRP_L, ALB_CR_L

Data citation:

Centers for Disease Control and Prevention (CDC). National Center for Health Statistics (NCHS). National Health and Nutrition Examination Survey Data. Hyattsville, MD: U.S. Department of Health and Human Services, Centers for Disease Control and Prevention, 2021-2023, https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023

## Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. In the repository folder, run:

```bash
uv sync                                   # creates .venv with the pinned package versions
uv run masld-reproduce                    # downloads the data and writes everything to results/
uv run pytest                             # compares results/ with the published numbers
uv run jupyter lab notebooks/reproduce.ipynb
```

`uv sync` needs Python 3.11 or 3.12. If uv cannot download one, point it at an installed interpreter, for example `uv sync --python /path/to/python3.12`.

`uv run masld-reproduce --skip-download` reuses files already in `data/raw/`. `--skip-figures` skips the UMAP and plots.

## What the pipeline does

1. **Download** (`download.py`). Fetches the XPT files that are not yet in `data/raw/` and writes `data/raw/manifest.json` with SHA-256 sums. For the 13 files whose original hash was recorded (listed in `download.py`), the manifest notes whether the download is the same file.
2. **Cohort** (`cohort.py`). Merges the tables on `SEQN` (11,933 participants), derives the analysis variables (alcohol in g/day, HOMA-IR, waist-to-height ratio, eGFR by CKD-EPI 2021, effective fasting time, treatment flags, FIB-4) and applies the eligibility steps.
3. **Clustering** (`clustering.py`). Four sets of inputs, A to D (below), each clustered on two cohorts: the 1,075 people with complete data for all four sets (runs `common_A` to `common_D`), and everyone with complete data for that set (runs `max_A` to `max_D`). For B and D both cohorts are the same 1,075 people, so those results appear twice. Each run uses k-means with k = 4 on standardized inputs, with log(1 + x) for HOMA-IR, triglycerides and hs-CRP, 50 random starts and seed 20261102. Cluster numbers are matched across runs by overlap. The same module runs the stability checks: 30 new starts, 100 subsamples of 80%, 30 split-half tests, k = 3 and 5, Ward clustering, scaling with `RobustScaler`, other transformations, and three cohort restrictions.
4. **Statistics** (`statistics.py`). Compares clusters on log liver stiffness, stiffness of at least 8, 12 and 15 kPa, and ALT, AST, GGT, ALP, bilirubin, albumin, platelets and FIB-4, adjusted for age (restricted cubic spline) and sex. Continuous outcomes use OLS with HC3 errors. Binary outcomes use Firth logistic regression; for stiffness of at least 12 kPa the p-value comes from a 999-replicate parametric bootstrap. Each binary outcome also gets an unadjusted Monte Carlo test of the cluster-by-outcome table with fixed margins (19,999 simulated tables). Holm correction is applied separately to the primary outcomes (log stiffness and stiffness of at least 12 kPa) and to the secondary ones, and separately for the `common` and `max` runs. Survey-weighted estimates use the fasting subsample weights and the NHANES strata and PSUs. This step also writes the descriptive tables, the urine summary and the characteristics table of the paper.
5. **Figures** (`figures.py`). Figure 1 is a UMAP of the seven inputs of set C (n_neighbors 15, min_dist 0, random_state 42), used only for display. Figure 2 shows the share of each cluster above each stiffness cut-off with exact binomial 95% confidence intervals.

The input sets:

- A: CAP, HOMA-IR, HbA1c, triglycerides, HDL cholesterol, waist-to-height ratio
- B: A plus eGFR
- C: A plus hs-CRP (the main analysis in the paper, run `max_C`, n = 1,082)
- D: A plus eGFR and hs-CRP

## Cohort definition

The steps below are applied in this order. `results/cohort_flow.csv` has the counts.

- Kept: people in the original project selection. That selection drops anyone with a positive hepatitis B surface antigen or hepatitis C antibody, pregnancy, unknown alcohol intake, more than 30 g/day of alcohol for men or 20 g/day for women, or no CAP value, and requires at least one cardiometabolic risk factor (BMI, waist, triglycerides, HDL, HbA1c, fasting glucose, blood pressure, or treatment for diabetes, blood pressure or cholesterol).
- Kept: adults (18 or older) with a complete elastography exam, at least 10 valid measurements and a stiffness IQR/median below 30%, and a recorded negative result for both hepatitis tests. This step also drops missing or indeterminate hepatitis results, which the first step allowed.
- Kept: CAP of at least 249 dB/m and at least one cardiometabolic risk factor. 2,457 people meet all three steps.
- Excluded: the 11 participants from the preliminary clustering described below (2,446 left).
- Excluded: 119 people on insulin. Nobody had an unknown insulin status at this stage.
- Kept: people who fasted at least 8 and under 24 hours before the blood draw. Coffee or tea with milk or sugar, alcohol, gum, antacids and supplements taken after the last meal count as breaking the fast. 1,319 left.
- Kept: complete data for the inputs of each set. 1,082 for sets A and C, 1,075 for B and D.

## The 11 historical exclusions

A preliminary clustering, run on a wider set of measurements that included liver-related ones, put 11 people into a separate small group. All 11 had liver stiffness above 15 kPa. They were excluded at that stage, and the exclusion was carried into the final analysis.

The final clustering uses CAP but no liver stiffness or liver enzymes. This exclusion, however, came from a grouping that did use liver-related measurements, and liver stiffness is a study outcome, so it can bias the comparison of clusters. We keep it only so that the published numbers can be reproduced. `data/historical_exclusions.csv` lists the 11 NHANES participant numbers (`SEQN`). It is the only participant-level file in the repository.

## Runtime

On a Windows 11 laptop with one CPU thread (the code fixes numeric libraries to one thread so the results do not depend on the machine), `uv run masld-reproduce` took 4 to 5 minutes: about 2 minutes for clustering and stability checks, 1.5 to 2 minutes for the liver tests and under a minute for the figures. The first run also downloads about 16 MB, which took 30 seconds. The notebook does not read `results/`; it recomputes the main runs and the liver tests (without the stability checks) in about 2.5 minutes.

## Outputs

Everything goes to `results/` (not tracked by git):

- `cohort_flow.csv`, `data_audit.json`, `feature_distributions.csv`, `missing_data.csv`, `insulin_code_audit.csv`: cohort building
- `labels.npz`, `cluster_profiles.csv`, `method_sensitivity.csv` (including silhouette values), `stability_summary.csv`, `split_half_summary.csv`, `variant_comparisons.csv`, `cohort_sensitivities.csv`, `optimizer_diagnostic.csv`: clustering and its checks
- `liver_global.csv`, `liver_pairwise.csv`, `liver_adjusted_effects.csv`, `liver_thresholds.csv`, `firth_convergence.csv`: liver outcomes
- `survey_global.csv`, `survey_proportions.csv`, `survey_adjusted_effects.csv`, `survey_design.json`: survey-weighted estimates
- `numeric_descriptions.csv`, `flag_descriptions.csv`, `questionnaire_descriptions.csv`, `urine_summary.csv`: descriptions of every run and cluster
- `characteristics_table_C.csv`: the characteristics table of the paper
- `figures/Figure_1_UMAP_C.*`, `figures/Figure_2_LSM_C.*`: the two figures (PNG, SVG, PDF)
- `run_info.json`: package versions, timings and file hashes
- `analysis_frame.parquet`: the merged participant-level data used by all steps

`labels.npz`, `analysis_frame.parquet` and `figures/umap_coordinates.csv` hold one row per participant and stay on your machine.

## Checking the results

`uv run pytest` compares the new results with `tests/expected_results.json`, which holds aggregate values from the original analysis: cohort counts, cluster sizes for all eight runs, p-values before and after Holm correction, threshold counts and confidence intervals, silhouette and stability values, survey estimates, the urine summary and every cell of the characteristics table. Numbers must agree to a relative difference of 1e-9.

On Windows 11 with Python 3.12 and the versions in `uv.lock`, the outputs match the original files exactly, and both figures are identical pixel for pixel. Other operating systems or processors may give tiny floating-point differences. A test that fails by a small relative margin points to such a difference, not to a different analysis; changed cluster sizes or cohort counts would mean a real discrepancy.

One raw file on the CDC site differs from the copy used in the analysis. The analysis used the ALB_CR_L release dated 6 March 2025; CDC replaced it with a release dated 7 April 2025. The only change is in the 488 urine albumin values below the detection limit, now coded 0.01 mg/L instead of 0.21 mg/L (with the albumin-to-creatinine ratio recomputed for those rows). The download step therefore reports a hash mismatch for this file. Urine measures were used only descriptively, and the urine medians and quartiles by cluster are the same with either release.

## Citation

Article citation will be added after publication.

## License

MIT, see `LICENSE`.
