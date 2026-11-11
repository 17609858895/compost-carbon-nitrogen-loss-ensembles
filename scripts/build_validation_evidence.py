"""Build primary TC/TN validation, uncertainty, and applicability evidence."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_ROOT = PROJECT_ROOT / "tables"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_and_screen_features import CATEGORICAL, SEED, load_tables  # noqa: E402


PRIMARY_ENDPOINTS = ["TC", "TN"]
PRIMARY_MODELS = ["XGBoost-common", "Expert ensemble", "CompostGATE"]
N_BOOTSTRAP = 5000


def metric(y: np.ndarray, prediction: np.ndarray, name: str) -> float:
    if name == "r2":
        return float(r2_score(y, prediction))
    if name == "rmse":
        return float(np.sqrt(mean_squared_error(y, prediction)))
    if name == "mae":
        return float(mean_absolute_error(y, prediction))
    raise KeyError(name)


def finite_quantile(values: np.ndarray, coverage: float) -> float:
    values = np.asarray(values, dtype=float)
    n = len(values)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(values, level, method="higher"))


def primary_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = predictions.loc[
        predictions["endpoint"].isin(PRIMARY_ENDPOINTS)
        & predictions["model"].isin(PRIMARY_MODELS)
    ].copy()
    rows = []
    for (endpoint, model), group in primary.groupby(["endpoint", "model"], sort=False):
        rows.append(
            {
                "endpoint": endpoint,
                "model": model,
                "n": len(group),
                "r2": metric(group["y_true"].to_numpy(), group["y_pred"].to_numpy(), "r2"),
                "rmse": metric(group["y_true"].to_numpy(), group["y_pred"].to_numpy(), "rmse"),
                "mae": metric(group["y_true"].to_numpy(), group["y_pred"].to_numpy(), "mae"),
            }
        )
    return primary, pd.DataFrame(rows)


def clustered_bootstrap(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED + 99)
    metric_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    for endpoint in PRIMARY_ENDPOINTS:
        endpoint_data = primary.loc[primary["endpoint"] == endpoint]
        # Preserve every distinct report when resampling complete configurations.
        # The previous profile-only pivot silently kept just the first report.
        endpoint_data = endpoint_data.copy()
        endpoint_data["report_index"] = endpoint_data.groupby(
            ["model", "profile_id"], sort=False
        ).cumcount()
        wide_true = endpoint_data.pivot(
            index=["profile_id", "report_index"], columns="model", values="y_true"
        )
        wide_pred = endpoint_data.pivot(
            index=["profile_id", "report_index"], columns="model", values="y_pred"
        ).reindex(index=wide_true.index)
        if wide_true.isna().any().any() or wide_pred.isna().any().any():
            raise ValueError("Unpaired reports in cluster bootstrap")
        if not np.allclose(wide_true.to_numpy(), wide_true[["CompostGATE"]].to_numpy()):
            raise ValueError("Endpoint values do not agree across paired models")
        profile_index, profiles = pd.factorize(wide_true.index.get_level_values("profile_id"))
        y = wide_true["CompostGATE"].to_numpy()
        bootstrap_values: dict[tuple[str, str], list[float]] = {
            (model, name): [] for model in PRIMARY_MODELS for name in ["r2", "rmse", "mae"]
        }
        delta_values: dict[tuple[str, str], list[float]] = {
            (baseline, name): []
            for baseline in ["XGBoost-common", "Expert ensemble"]
            for name in ["rmse", "mae"]
        }
        sampled = rng.integers(0, len(profiles), size=(N_BOOTSTRAP, len(profiles)))
        cluster_n = np.bincount(profile_index)
        cluster_y = np.bincount(profile_index, weights=y)
        cluster_y2 = np.bincount(profile_index, weights=y * y)
        sample_n = cluster_n[sampled].sum(axis=1)
        sample_y = cluster_y[sampled].sum(axis=1)
        sample_tss = cluster_y2[sampled].sum(axis=1) - sample_y**2 / sample_n
        for model in PRIMARY_MODELS:
            error = y - wide_pred[model].to_numpy()
            cluster_se = np.bincount(profile_index, weights=error**2)
            cluster_ae = np.bincount(profile_index, weights=np.abs(error))
            sample_se = cluster_se[sampled].sum(axis=1)
            bootstrap_values[(model, "r2")] = 1 - sample_se / sample_tss
            bootstrap_values[(model, "rmse")] = np.sqrt(sample_se / sample_n)
            bootstrap_values[(model, "mae")] = cluster_ae[sampled].sum(axis=1) / sample_n
            # Independent audit of one resample against literal row expansion.
            literal_rows = np.concatenate([np.flatnonzero(profile_index == k) for k in sampled[0]])
            for name in ["r2", "rmse", "mae"]:
                assert np.isclose(bootstrap_values[(model, name)][0], metric(
                    y[literal_rows], wide_pred[model].to_numpy()[literal_rows], name
                ))
        for baseline in ["XGBoost-common", "Expert ensemble"]:
            for name in ["rmse", "mae"]:
                delta_values[(baseline, name)] = (
                    bootstrap_values[(baseline, name)] - bootstrap_values[("CompostGATE", name)]
                )
        for (model, name), values in bootstrap_values.items():
            array = np.asarray(values)
            metric_rows.append(
                {
                    "endpoint": endpoint,
                    "model": model,
                    "metric": name,
                    "estimate": metric(y, wide_pred[model].to_numpy(), name),
                    "ci_low": float(np.quantile(array, 0.025)),
                    "ci_high": float(np.quantile(array, 0.975)),
                }
            )
        for (baseline, name), values in delta_values.items():
            array = np.asarray(values)
            comparison_rows.append(
                {
                    "endpoint": endpoint,
                    "baseline": baseline,
                    "metric": name,
                    "improvement": metric(y, wide_pred[baseline].to_numpy(), name)
                    - metric(y, wide_pred["CompostGATE"].to_numpy(), name),
                    "bootstrap_mean_improvement": float(np.mean(array)),
                    "ci_low": float(np.quantile(array, 0.025)),
                    "ci_high": float(np.quantile(array, 0.975)),
                    "bootstrap_probability_improvement": float(np.mean(array > 0)),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(comparison_rows)


def cross_fold_intervals(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_data = primary.loc[primary["model"] == "CompostGATE"].copy()
    rows: list[dict[str, object]] = []
    for endpoint in PRIMARY_ENDPOINTS:
        endpoint_data = model_data.loc[model_data["endpoint"] == endpoint]
        for fold in sorted(endpoint_data["outer_fold"].unique()):
            calibration = endpoint_data.loc[endpoint_data["outer_fold"] != fold]
            test = endpoint_data.loc[endpoint_data["outer_fold"] == fold]
            residual = np.abs(calibration["y_true"] - calibration["y_pred"]).to_numpy()
            q80 = finite_quantile(residual, 0.80)
            q95 = finite_quantile(residual, 0.95)
            for row in test.itertuples(index=False):
                rows.append(
                    {
                        "outer_fold": int(fold),
                        "endpoint": endpoint,
                        "profile_id": int(row.profile_id),
                        "y_true": float(row.y_true),
                        "y_pred": float(row.y_pred),
                        "lower80": float(row.y_pred - q80),
                        "upper80": float(row.y_pred + q80),
                        "lower95": float(row.y_pred - q95),
                        "upper95": float(row.y_pred + q95),
                        "q80": q80,
                        "q95": q95,
                    }
                )
    intervals = pd.DataFrame(rows)
    summary_rows = []
    for endpoint, group in intervals.groupby("endpoint"):
        summary_rows.append(
            {
                "endpoint": endpoint,
                "n": len(group),
                "coverage80": float(
                    ((group["y_true"] >= group["lower80"]) & (group["y_true"] <= group["upper80"])).mean()
                ),
                "coverage95": float(
                    ((group["y_true"] >= group["lower95"]) & (group["y_true"] <= group["upper95"])).mean()
                ),
                "mean_width80": float((group["upper80"] - group["lower80"]).mean()),
                "mean_width95": float((group["upper95"] - group["lower95"]).mean()),
            }
        )
    return intervals, pd.DataFrame(summary_rows)


def pairwise_gower(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> np.ndarray:
    categorical = [feature for feature in CATEGORICAL if feature in features]
    numeric = [feature for feature in features if feature not in categorical]
    distance = np.zeros((len(test), len(train)), dtype=float)
    for feature in categorical:
        left = test[feature].astype(str).to_numpy()[:, None]
        right = train[feature].astype(str).to_numpy()[None, :]
        distance += (left != right).astype(float)
    for feature in numeric:
        train_values = train[feature].to_numpy(dtype=float)
        scale = float(np.nanmax(train_values) - np.nanmin(train_values))
        if scale <= 0:
            continue
        left = test[feature].to_numpy(dtype=float)[:, None]
        right = train_values[None, :]
        distance += np.abs(left - right) / scale
    return distance / len(features)


def applicability(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    observations = pd.read_csv(PROCESSED_ROOT / "heterogeneous_observations.csv")
    _, _, common_features = load_tables()
    compost = primary.loc[primary["model"] == "CompostGATE"]
    rows: list[dict[str, object]] = []
    for endpoint in PRIMARY_ENDPOINTS:
        endpoint_observations = observations.loc[observations["endpoint"] == endpoint]
        endpoint_predictions = compost.loc[compost["endpoint"] == endpoint]
        for fold in range(1, 6):
            train = endpoint_observations.loc[endpoint_observations["fold"] != fold]
            test = endpoint_observations.loc[endpoint_observations["fold"] == fold]
            pred = endpoint_predictions.loc[endpoint_predictions["outer_fold"] == fold]
            # Pair repeated reports by their preserved within-fold row order.
            test = test.reset_index(drop=True)
            pred = pred.reset_index(drop=True)
            if not np.array_equal(test["profile_id"], pred["profile_id"]):
                raise ValueError("Prediction/configuration row order mismatch")
            if not np.allclose(test["target"], pred["y_true"]):
                raise ValueError("Prediction/observation label mismatch")
            distances = pairwise_gower(train, test, common_features)
            nearest = distances.min(axis=1)
            train_distances = pairwise_gower(train, train, common_features)
            np.fill_diagonal(train_distances, np.inf)
            train_nearest = np.sort(train_distances.min(axis=1))
            percentiles = np.searchsorted(train_nearest, nearest, side="right") / len(train_nearest)
            for row, prediction_row, distance, percentile in zip(
                test.itertuples(index=False), pred.itertuples(index=False), nearest, percentiles
            ):
                rows.append(
                    {
                        "outer_fold": fold,
                        "endpoint": endpoint,
                        "profile_id": int(row.profile_id),
                        "novelty": float(distance),
                        "novelty_percentile": float(percentile),
                        "y_true": float(prediction_row.y_true),
                        "y_pred": float(prediction_row.y_pred),
                        "absolute_error": float(abs(prediction_row.y_true - prediction_row.y_pred)),
                    }
                )
    evidence = pd.DataFrame(rows)
    evidence["support_bin"] = pd.cut(
        evidence["novelty_percentile"],
        bins=[-np.inf, 0.50, 0.80, 1.0],
        labels=["Core", "Edge", "Outside-like"],
    )
    summary = (
        evidence.groupby(["endpoint", "support_bin"], observed=False)
        .agg(n=("profile_id", "size"), mae=("absolute_error", "mean"), novelty=("novelty", "mean"))
        .reset_index()
    )
    return evidence, summary


def main() -> None:
    predictions = pd.read_csv(TABLE_ROOT / "compostgate_oof_predictions.csv")
    primary, metrics = primary_tables(predictions)
    primary.to_csv(TABLE_ROOT / "primary_oof_predictions.csv", index=False)
    metrics.to_csv(TABLE_ROOT / "primary_overall_metrics.csv", index=False)
    bootstrap, comparisons = clustered_bootstrap(primary)
    bootstrap.to_csv(TABLE_ROOT / "primary_metric_bootstrap.csv", index=False)
    comparisons.to_csv(TABLE_ROOT / "primary_paired_comparisons.csv", index=False)
    intervals, coverage = cross_fold_intervals(primary)
    intervals.to_csv(TABLE_ROOT / "primary_cross_fold_intervals.csv", index=False)
    coverage.to_csv(TABLE_ROOT / "primary_interval_coverage.csv", index=False)
    applicability_rows, applicability_summary = applicability(primary)
    applicability_rows.to_csv(TABLE_ROOT / "primary_applicability_rows.csv", index=False)
    applicability_summary.to_csv(TABLE_ROOT / "primary_applicability_summary.csv", index=False)
    print("Primary metrics")
    print(metrics.to_string(index=False))
    print("\nPaired bootstrap comparisons")
    print(comparisons.to_string(index=False))
    print("\nInterval coverage")
    print(coverage.to_string(index=False))
    print("\nApplicability")
    print(applicability_summary.to_string(index=False))


if __name__ == "__main__":
    main()
