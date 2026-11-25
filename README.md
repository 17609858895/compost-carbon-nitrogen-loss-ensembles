# Expert ensembles for carbon and nitrogen loss prediction from incomplete composting records

Code, data and result tables for the study *Expert ensembles trained on incomplete multi-endpoint data predict carbon and
nitrogen losses during composting* (manuscript under review).

The study asks how much predictive information partially labelled composting records retain. Seven endpoint tables of a
public compilation (CH4-C, CO2-C, N2O-N, NH3-N, total carbon and total nitrogen losses, and the germination index) contain
2,114 model observations across 1,251 process configurations, of which only 36 report all seven endpoints.
Endpoint-specific XGBoost, LightGBM and ExtraTrees experts are trained on all available labels and combined with
cross-fitted weights; an independent and a signed-graph residual correction are added behind calibration gates (the full
pipeline is called CompostGATE). Matched controls add one component at a time, so that the contributions of data retention,
feature view, model-family diversity, weight learning and residual transfer can be separated.

## Repository layout

| Path | Content |
|---|---|
| `data/raw/` | The seven endpoint tables of the public data release (unchanged). |
| `data/processed/` | Model observations and the configuration-to-fold assignment of the reference split. |
| `scripts/` | Model fitting, validation, analysis and plotting code. |
| `tables/` | Result tables written by the scripts (predictions, metrics, intervals, summaries). |

## Data

The endpoint tables come from the data release of Zhang et al. (2026), *Machine learning-optimized composting strategies can
enhance nutrient recycling and transform food system waste into a net carbon sink*, Nature Food 7, 601-612,
https://doi.org/10.1038/s43016-026-01361-w (repository https://github.com/junyuyang7/Composting_strategy_optimization, commit `ec998a09db7301fe9ad3781ff3a222ae0354711b`). They are
redistributed here under the MIT licence of that repository; see `data/UPSTREAM_LICENSE`. The release contains no
record-to-study identifiers and no dictionary for the integer feedstock and additive codes.

## Environment

Python 3.12.3 with the packages in `requirements.txt` (numpy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1, scipy 1.13.1,
xgboost 3.2.0, lightgbm 4.6.0, matplotlib 3.9.2, seaborn 0.13.2, networkx 3.3; PyTorch 2.13.0 on CPU for the two multitask controls).

```bash
pip install -r requirements.txt
```

## Reproducing the analyses

All commands are run from the repository root. Scripts read `data/` and write to `tables/`; the result tables in this
repository are the outputs of these commands. The reference seed is 20260809 and the repeated evaluations use seeds
20260809-20260818.

| Step | Command | Output |
|---|---|---|
| Model observations, folds and feature views | `python scripts/audit_and_screen_features.py` | `data/processed/`, `tables/data_structure_audit.csv`, `tables/feature_screen_*.csv` |
| Reference-split pipeline | `python scripts/run_compostgate.py` | `tables/compostgate_*.csv` |
| Bootstrap intervals and data support | `python scripts/build_validation_evidence.py` | `tables/primary_*.csv` |
| Permutation importance and response profiles | `python scripts/build_process_interpretation.py` | `tables/process_*.csv` |
| Target-scale comparison | `python scripts/screen_target_transforms.py`; `python scripts/matched_target_screen_20260912.py` | `tables/target_transform_screen.csv`, `tables/evidence_revision_20260912/` |
| Ten repeated partitions and matched controls | `python scripts/run_evidence_revision_20260912.py --mode repeat --seeds 20260809 ... 20260818` | `tables/evidence_revision_20260912/repeat_seed_*/` |
| Split-conformal intervals | `python scripts/run_evidence_revision_20260912.py --mode conformal` | `tables/evidence_revision_20260912/split_conformal/` |
| Masked multitask controls | `python scripts/mtl_baselines_20260912.py` | `tables/evidence_revision_20260912/mtl_baselines/` |
| Elemental balance checks | `python scripts/audit_revision_20260912.py` | `tables/evidence_revision_20260912/mass_balance_*.csv` |
| Summary of repeated validation | `python scripts/summarize_evidence_revision_20260912.py` | `tables/evidence_revision_20260912/repeated_summary.csv` and related files |
| Gate tolerance, raw inner gains and graph stability | `python scripts/revision_bt_20261025.py --mode thresholds --seeds 20260809 ... 20260818` | `tables/revision_bt_20261025/thresholds/` |
| Process-system-blocked validation | `python scripts/revision_bt_20261025.py --mode system --seeds 20260809 ... 20260818` | `tables/revision_bt_20261025/system_blocked/` |
| Elemental balance exclusion | `python scripts/revision_bt_20261025.py --mode balance --seeds 20260809 ... 20260818` | `tables/revision_bt_20261025/balance_exclusion/` |
| Complete-case, size-matched and learning-curve controls | `python scripts/revision_bt_20261025.py --mode size --seeds 20260809 ... 20260818` | `tables/revision_bt_20261025/size_matched/` |
| Locally normalized conformal intervals | `python scripts/revision_bt_20261025.py --mode conformal` | `tables/revision_bt_20261025/normalized_conformal/` |
| Grouped permutation and leave-group-out importance | `python scripts/revision_bt_20261025.py --mode importance` | `tables/revision_bt_20261025/grouped_importance/` |
| Paired ten-seed contrasts and all summaries | `python scripts/summarize_revision_bt_20261025.py` | `tables/revision_bt_20261025/revision_numbers.json` and summary tables |
| Model size (fitted parameters per outer fold) | `python scripts/parameter_count_bt_20261125.py` | `tables/revision2_bt_20261125/` |

The repeated analyses refit the pipeline for every seed and design and are computationally heavy;
`summarize_revision_bt_20261025.py` only reads the stored predictions.

### Figures

`python scripts/fig1_workflow_bt_20261025.py` draws the workflow figure, `python scripts/figures_evidence_revision_20260912.py`
the result figures (prediction and controls, weights and gates, calibration, interpretation, elemental balance and repeated
validation), `python scripts/figures_bt_revision_20261025.py` the paired-contrast and size-matched figures, and
`python scripts/graphical_abstract_bt_20261025.py` the graphical abstract. `python scripts/figures_bt_revision2_20261125.py` redraws the data-structure, weights-and-gates and interpretation figures with the final axis and predictor labels (it uses the plotting functions in `generate_figures_1_7.py`). Figures are written to `figures/`.

## Main results

| Full pipeline | Total carbon loss | Total nitrogen loss |
|---|---:|---:|
| Reference-split R2 (configuration-blocked) | 0.742 | 0.718 |
| Ten-seed R2, mean +/- SD | 0.746 +/- 0.021 | 0.701 +/- 0.013 |
| Six-expert equal average, ten-seed R2 | 0.752 +/- 0.017 | 0.694 +/- 0.012 |
| Process-system-blocked R2, ten seeds | 0.105 +/- 0.074 | 0.168 +/- 0.041 |
| Mean width of 95% split-conformal intervals (percentage points) | 52.7 | 37.7 |

Configuration-blocked accuracy describes interpolation within documented process systems; the models have not been
validated on study-identified external data.

## Licence

The code is released under the MIT licence (`LICENSE`). The endpoint tables in `data/raw/` remain under the licence of their
source repository (`data/UPSTREAM_LICENSE`).
