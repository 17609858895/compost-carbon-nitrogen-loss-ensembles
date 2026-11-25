# Model size of the fitted pipeline

`scripts/parameter_count_bt_20261125.py` refits the reference split (seed 20260809) with the unchanged implementation, records every fitted model and counts its size. Run from the repository root:

```bash
python scripts/parameter_count_bt_20261125.py
```

The refit must reproduce the stored full-pipeline predictions in `tables/evidence_revision_20260912/repeat_seed_20260809/`; the script asserts a maximum absolute difference below 10⁻⁵ percentage points (observed 1.6 × 10⁻⁶).

| File | Content |
|---|---|
| `parameter_counts.json` | Summary of the counts below |
| `expert_tree_sizes.csv` | Trees, split nodes and leaves of the 42 final experts in each outer fold |
| `combination_parameters.csv` | Expert weights (total, free, non-zero), graph edges and gates per fold |
| `residual_heads.csv` | Selected model, gate, inputs and coefficient or node count of the four residual heads per fold |

Per outer fold (reference split):

| Component | Size |
|---|---|
| Tree experts | 42 models (6 × 7 endpoints), 16,800 trees, mean 584,341 leaves and 567,541 split nodes (ExtraTrees about 500,000 leaves); TC experts about 77,600 leaves, TN experts about 133,600 |
| Expert weights | 42 (35 free under the unit-sum constraint; 27.4 non-zero on average) |
| Graph edges | 21 (all endpoint pairs had at least 15 shared configurations in every fold) |
| Gates | 4 (2 per target) |
| Residual heads | Independent heads: Huber regression, 2 coefficients each. Graph heads: Huber regression with 12 coefficients (11 inputs and an intercept; one input is always zero) or XGBoost with 120 depth-2 trees (774–824 split nodes and leaves); 5 of the 10 reference-split graph heads were boosted trees |

With both graph heads linear, the stages after the experts have 42 + 21 + 4 + 2 × 2 + 2 × 12 = 95 parameters. Across all 100 seed–target–fold graph-head fits in `tables/evidence_revision_20260912/`, Huber regression was selected 61 times, the shallow XGBoost ensemble 35 times and the stump ensemble 4 times.
