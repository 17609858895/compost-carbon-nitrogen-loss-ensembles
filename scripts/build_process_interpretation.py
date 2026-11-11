"""Cross-fitted interpretation of the CompostGATE expert skip branch."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_ROOT = PROJECT_ROOT / "tables"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_and_screen_features import SEED  # noqa: E402
from run_compostgate import (  # noqa: E402
    CANDIDATES,
    endpoint_features,
    load_observations,
    rmse,
)


PRIMARY_ENDPOINTS = ["TC", "TN"]
N_REPEATS = 10
CONTROLLABLE = [
    "Initial C/N (%)",
    "Initial Moisture Content (%)",
    "Turning times",
    "Period (d)",
    "Application Rate (%DW)",
    "Compost volume (m3)",
    "V2_Ventilation Interval (min)",
    "V3_Ventilation Duration (min)",
    "V4_Ventilation Day",
    "V5_Ventilation rate (L/min/kg iniDW)",
]


def main() -> None:
    observations, common_features, union_features = load_observations()
    weight_table = pd.read_csv(TABLE_ROOT / "compostgate_expert_weights.csv")
    importance_rows: list[dict[str, object]] = []
    response_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(SEED + 1200)

    global_grids: dict[tuple[str, str], np.ndarray] = {}
    for endpoint in PRIMARY_ENDPOINTS:
        endpoint_data = observations.loc[observations["endpoint"] == endpoint]
        for feature in CONTROLLABLE:
            low, high = endpoint_data[feature].quantile([0.05, 0.95]).to_numpy(dtype=float)
            if np.isfinite(low) and np.isfinite(high) and high > low:
                global_grids[(endpoint, feature)] = np.linspace(low, high, 25)

    for endpoint in PRIMARY_ENDPOINTS:
        endpoint_data = observations.loc[observations["endpoint"] == endpoint].reset_index(drop=True)
        target_sd = max(float(endpoint_data["target"].std(ddof=1)), 1e-12)
        for fold in range(1, 6):
            train = endpoint_data.loc[endpoint_data["fold"] != fold].reset_index(drop=True)
            test = endpoint_data.loc[endpoint_data["fold"] == fold].reset_index(drop=True)
            fold_weights = (
                weight_table.loc[
                    (weight_table["outer_fold"] == fold)
                    & (weight_table["endpoint"] == endpoint)
                ]
                .set_index("candidate")["weight"]
                .reindex([candidate.name for candidate in CANDIDATES])
                .to_numpy(dtype=float)
            )
            estimators: list[tuple[object, list[str]]] = []
            for candidate_index, candidate in enumerate(CANDIDATES):
                features = endpoint_features(
                    endpoint_data, common_features, union_features, candidate
                )
                estimator = candidate.make(
                    features,
                    seed=SEED + fold * 1000 + 900 + candidate_index,
                )
                estimator.fit(train[features], train["target"])
                estimators.append((estimator, features))

            def predict(frame: pd.DataFrame) -> np.ndarray:
                values = np.zeros(len(frame), dtype=float)
                for weight, (estimator, features) in zip(fold_weights, estimators):
                    if weight <= 1e-10:
                        continue
                    values += weight * estimator.predict(frame[features])
                return values

            baseline_prediction = predict(test)
            baseline_nrmse = rmse(test["target"].to_numpy(), baseline_prediction) / target_sd
            for feature in common_features:
                for repeat in range(1, N_REPEATS + 1):
                    shuffled = test.copy()
                    shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
                    permuted = predict(shuffled)
                    importance_rows.append(
                        {
                            "endpoint": endpoint,
                            "outer_fold": fold,
                            "feature": feature,
                            "repeat": repeat,
                            "delta_nrmse": float(
                                rmse(test["target"].to_numpy(), permuted) / target_sd
                                - baseline_nrmse
                            ),
                        }
                    )

            for feature in CONTROLLABLE:
                grid = global_grids.get((endpoint, feature))
                if grid is None:
                    continue
                for quantile_index, value in enumerate(grid):
                    perturbed = test.copy()
                    perturbed[feature] = value
                    response = predict(perturbed)
                    response_rows.append(
                        {
                            "endpoint": endpoint,
                            "outer_fold": fold,
                            "feature": feature,
                            "grid_index": quantile_index,
                            "feature_value": float(value),
                            "mean_prediction": float(np.mean(response)),
                            "prediction_sd": float(np.std(response, ddof=1)),
                            "n_test": int(len(response)),
                        }
                    )
            print(f"interpretation {endpoint} fold {fold} complete", flush=True)

    importance = pd.DataFrame(importance_rows)
    responses = pd.DataFrame(response_rows)
    importance.to_csv(TABLE_ROOT / "process_permutation_importance.csv", index=False)
    responses.to_csv(TABLE_ROOT / "process_response_curves.csv", index=False)
    summary = (
        importance.groupby(["endpoint", "feature"], as_index=False)
        .agg(mean_delta_nrmse=("delta_nrmse", "mean"), sd_delta_nrmse=("delta_nrmse", "std"))
        .sort_values(["endpoint", "mean_delta_nrmse"], ascending=[True, False])
    )
    summary.to_csv(TABLE_ROOT / "process_permutation_importance_summary.csv", index=False)
    print(summary.groupby("endpoint").head(8).to_string(index=False))


if __name__ == "__main__":
    main()
