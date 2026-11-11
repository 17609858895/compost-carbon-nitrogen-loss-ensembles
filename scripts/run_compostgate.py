"""Nested configuration-blocked evaluation of the CompostGATE model.

CompostGATE is a gated adaptive task-relational ensemble for sparse
multi-endpoint compost data.  Each endpoint first receives a strong convex
ensemble of tree experts.  Expert weights are learned from inner out-of-fold
predictions and may mix the 20 common inputs with endpoint-specific initial
state inputs.  A training-only task graph is then estimated from cross-fitted
expert residuals.  A robust independent residual head first corrects each
endpoint, after which a graph residual head can add relational transfer.  Each
cross-fitted no-harm gate shrinks an unreliable correction to zero, so the graph
stage exactly returns the independently gated prediction when transfer closes.

All outer-test predictions are generated without using labels or fitted
preprocessing from the corresponding configuration fold.
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from lightgbm import LGBMRegressor


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
TABLE_ROOT = PROJECT_ROOT / "tables"
MODEL_ROOT = PROJECT_ROOT / "models"
TABLE_ROOT.mkdir(parents=True, exist_ok=True)
MODEL_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_and_screen_features import (  # noqa: E402
    CATEGORICAL,
    ENDPOINT_ORDER,
    SEED,
    load_tables,
)


OUTER_SPLITS = 5
INNER_SPLITS = 3
META_SPLITS = 3
MIN_EDGE_OVERLAP = 15
EDGE_SHRINKAGE = 20.0
MIN_RELATIVE_META_GAIN = 0.0025
# Only carbon and nitrogen loss are reported as prediction endpoints.  The five
# remaining labels are retained exclusively as training-time auxiliary tasks for
# the residual graph; they are never promoted to additional headline outcomes.
PRIMARY_ENDPOINTS = ["TC", "TN"]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or float(np.std(y_true)) == 0:
        return float("nan")
    return float(r2_score(y_true, y_pred))


def deterministic_fold_map(profile_ids: np.ndarray, n_splits: int, seed: int) -> dict[int, int]:
    unique = np.array(sorted(set(int(value) for value in profile_ids)))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    result: dict[int, int] = {}
    for fold, (_, validation) in enumerate(splitter.split(unique), start=1):
        for profile_id in unique[validation]:
            result[int(profile_id)] = fold
    return result


def load_observations() -> tuple[pd.DataFrame, list[str], list[str]]:
    path = PROCESSED_ROOT / "heterogeneous_observations.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Run audit_and_screen_features.py before run_compostgate.py"
        )
    observations = pd.read_csv(path)
    tables, _, common_features = load_tables()
    union_features = sorted(
        set().union(*(set(frame.columns[:-1]) for frame in tables.values()))
    )
    if observations["fold"].nunique() != OUTER_SPLITS:
        raise ValueError("Unexpected outer-fold manifest")
    return observations, common_features, union_features


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    categorical = [feature for feature in CATEGORICAL if feature in features]
    numeric = [feature for feature in features if feature not in categorical]
    return ColumnTransformer(
        [
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))]),
                numeric,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


@dataclass(frozen=True)
class Candidate:
    model: str
    input_view: str

    @property
    def name(self) -> str:
        return f"{self.model}-{self.input_view}"

    def make(self, features: list[str], seed: int) -> Pipeline:
        if self.model == "XGBoost":
            estimator = XGBRegressor(
                n_estimators=420,
                max_depth=3,
                learning_rate=0.03,
                min_child_weight=3,
                subsample=0.84,
                colsample_bytree=0.84,
                reg_lambda=7.0,
                reg_alpha=0.08,
                objective="reg:squarederror",
                random_state=seed,
                n_jobs=2,
            )
        elif self.model == "LightGBM":
            estimator = LGBMRegressor(
                n_estimators=420,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.03,
                min_child_samples=12,
                subsample=0.84,
                colsample_bytree=0.84,
                reg_lambda=7.0,
                reg_alpha=0.08,
                random_state=seed,
                n_jobs=2,
                verbosity=-1,
            )
        elif self.model == "ExtraTrees":
            estimator = ExtraTreesRegressor(
                n_estimators=360,
                min_samples_leaf=2,
                max_features=0.80,
                random_state=seed,
                n_jobs=2,
            )
        else:
            raise KeyError(self.model)
        return Pipeline([("prep", make_preprocessor(features)), ("model", estimator)])


CANDIDATES = [
    Candidate(model=model, input_view=view)
    for model in ["XGBoost", "LightGBM", "ExtraTrees"]
    for view in ["common", "heterogeneous"]
]


def simplex_weights(predictions: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Nonnegative, sum-to-one ensemble weights with weak uniform shrinkage."""

    n_models = predictions.shape[1]
    uniform = np.repeat(1.0 / n_models, n_models)
    scale = max(float(np.var(target)), 1e-12)

    def objective(weights: np.ndarray) -> float:
        error = target - predictions @ weights
        penalty = 0.01 * float(np.sum((weights - uniform) ** 2))
        return float(np.mean(error**2) / scale + penalty)

    result = minimize(
        objective,
        x0=uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda value: float(np.sum(value) - 1.0)},
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    weights = np.asarray(result.x if result.success else uniform, dtype=float)
    weights = np.clip(weights, 0.0, None)
    if float(weights.sum()) <= 0:
        return uniform
    return weights / weights.sum()


def endpoint_features(
    endpoint_data: pd.DataFrame,
    common_features: list[str],
    union_features: list[str],
    candidate: Candidate,
) -> list[str]:
    if candidate.input_view == "common":
        return common_features
    return [feature for feature in union_features if endpoint_data[feature].notna().any()]


def fit_endpoint_experts(
    endpoint: str,
    outer_fold: int,
    outer_train_all: pd.DataFrame,
    outer_test_all: pd.DataFrame,
    common_features: list[str],
    union_features: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]], np.ndarray]:
    """Return cross-fitted train context and full-fit test context for one task."""

    own_train = outer_train_all.loc[outer_train_all["endpoint"] == endpoint]
    profile_map = deterministic_fold_map(
        outer_train_all["profile_id"].to_numpy(),
        n_splits=INNER_SPLITS,
        seed=SEED + 100 * outer_fold,
    )
    candidate_train_predictions = np.full(
        (len(outer_train_all), len(CANDIDATES)), np.nan, dtype=float
    )
    candidate_test_predictions = np.full(
        (len(outer_test_all), len(CANDIDATES)), np.nan, dtype=float
    )

    for inner_fold in range(1, INNER_SPLITS + 1):
        train_profiles = {
            profile_id for profile_id, fold in profile_map.items() if fold != inner_fold
        }
        validation_mask = outer_train_all["profile_id"].map(profile_map).to_numpy() == inner_fold
        fit_data = own_train.loc[own_train["profile_id"].isin(train_profiles)]
        for candidate_index, candidate in enumerate(CANDIDATES):
            features = endpoint_features(own_train, common_features, union_features, candidate)
            estimator = candidate.make(
                features,
                seed=SEED + outer_fold * 1000 + inner_fold * 100 + candidate_index,
            )
            estimator.fit(fit_data[features], fit_data["target"].to_numpy())
            candidate_train_predictions[validation_mask, candidate_index] = estimator.predict(
                outer_train_all.loc[validation_mask, features]
            )

    own_mask = outer_train_all["endpoint"].to_numpy() == endpoint
    own_candidate_oof = candidate_train_predictions[own_mask]
    if np.isnan(own_candidate_oof).any():
        raise RuntimeError(f"Incomplete inner OOF predictions for {endpoint}")
    weights = simplex_weights(own_candidate_oof, own_train["target"].to_numpy())

    for candidate_index, candidate in enumerate(CANDIDATES):
        features = endpoint_features(own_train, common_features, union_features, candidate)
        estimator = candidate.make(
            features,
            seed=SEED + outer_fold * 1000 + 900 + candidate_index,
        )
        estimator.fit(own_train[features], own_train["target"].to_numpy())
        candidate_test_predictions[:, candidate_index] = estimator.predict(
            outer_test_all[features]
        )

    context_train = candidate_train_predictions @ weights
    context_test = candidate_test_predictions @ weights
    weight_rows = [
        {
            "outer_fold": outer_fold,
            "endpoint": endpoint,
            "candidate": candidate.name,
            "weight": float(weight),
        }
        for candidate, weight in zip(CANDIDATES, weights)
    ]
    xgb_common_index = next(
        index
        for index, candidate in enumerate(CANDIDATES)
        if candidate.model == "XGBoost" and candidate.input_view == "common"
    )
    return (
        context_train,
        context_test,
        weights,
        weight_rows,
        candidate_test_predictions[:, xgb_common_index],
    )


def learn_task_graph(
    outer_train_all: pd.DataFrame,
    train_context: np.ndarray,
    target_mean: np.ndarray,
    target_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    residual_rows: list[dict[str, object]] = []
    for task_index, endpoint in enumerate(ENDPOINT_ORDER):
        mask = outer_train_all["endpoint"].to_numpy() == endpoint
        data = outer_train_all.loc[mask]
        residual = (
            data["target"].to_numpy() - train_context[mask, task_index]
        ) / target_scale[task_index]
        for profile_id, value in zip(data["profile_id"], residual):
            residual_rows.append(
                {"profile_id": int(profile_id), "endpoint": endpoint, "residual": float(value)}
            )
    residual_frame = pd.DataFrame(residual_rows)
    pivot = residual_frame.pivot_table(
        index="profile_id", columns="endpoint", values="residual", aggfunc="median"
    ).reindex(columns=ENDPOINT_ORDER)
    adjacency = np.zeros((len(ENDPOINT_ORDER), len(ENDPOINT_ORDER)), dtype=float)
    overlap = np.zeros_like(adjacency)
    for i in range(len(ENDPOINT_ORDER)):
        adjacency[i, i] = 1.0
        overlap[i, i] = float(pivot.iloc[:, i].notna().sum())
        for j in range(i + 1, len(ENDPOINT_ORDER)):
            both = pivot.iloc[:, [i, j]].dropna()
            n_shared = len(both)
            overlap[i, j] = overlap[j, i] = float(n_shared)
            if n_shared < MIN_EDGE_OVERLAP:
                continue
            correlation = float(both.corr().iloc[0, 1])
            if not np.isfinite(correlation):
                continue
            reliability = n_shared / (n_shared + EDGE_SHRINKAGE)
            weight = correlation * reliability
            adjacency[i, j] = adjacency[j, i] = weight
    return adjacency, overlap


def standardized_context(
    predictions: np.ndarray, target_mean: np.ndarray, target_scale: np.ndarray
) -> np.ndarray:
    return (predictions - target_mean[None, :]) / target_scale[None, :]


def meta_features(z: np.ndarray, adjacency: np.ndarray, task_index: int, graph: bool) -> np.ndarray:
    own = z[:, [task_index]]
    if not graph:
        return own
    edge = adjacency[task_index].copy()
    edge[task_index] = 0.0
    weighted_neighbors = z * edge[None, :]
    denominator = max(float(np.sum(np.abs(edge))), 1e-12)
    message = weighted_neighbors.sum(axis=1, keepdims=True) / denominator
    disagreement = np.sqrt(
        np.sum(np.abs(edge)[None, :] * (z - own) ** 2, axis=1, keepdims=True) / denominator
    )
    return np.column_stack([own, weighted_neighbors, message, disagreement, own * message])


def collision_weights(data: pd.DataFrame) -> np.ndarray:
    target_scale = max(float(data["target"].std(ddof=1)), 1e-12)
    conflict = data["target_iqr"].fillna(0.0).to_numpy(dtype=float) / target_scale
    replicate = data["replicate_count"].fillna(1.0).to_numpy(dtype=float)
    return np.sqrt(replicate) / (1.0 + conflict)


def make_calibrator(name: str, seed: int) -> Pipeline:
    if name == "Huber":
        estimator = HuberRegressor(epsilon=1.35, alpha=0.15, max_iter=1000)
    elif name == "XGB-stump":
        estimator = XGBRegressor(
            n_estimators=100,
            max_depth=1,
            learning_rate=0.035,
            min_child_weight=10,
            subsample=0.82,
            colsample_bytree=0.82,
            reg_lambda=12.0,
            reg_alpha=0.25,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=2,
        )
    elif name == "XGB-shallow":
        estimator = XGBRegressor(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.025,
            min_child_weight=12,
            subsample=0.82,
            colsample_bytree=0.82,
            reg_lambda=15.0,
            reg_alpha=0.30,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=2,
        )
    else:
        raise KeyError(name)
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def fit_gated_calibrator(
    endpoint: str,
    outer_fold: int,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    train_base: np.ndarray,
    test_base: np.ndarray,
    train_z: np.ndarray,
    test_z: np.ndarray,
    adjacency: np.ndarray,
    target_scale: float,
    graph: bool,
) -> tuple[np.ndarray, np.ndarray, float, float, float, str]:
    task_index = ENDPOINT_ORDER.index(endpoint)
    x_train = meta_features(train_z, adjacency, task_index, graph=graph)
    x_test = meta_features(test_z, adjacency, task_index, graph=graph)
    residual = (train_data["target"].to_numpy() - train_base) / target_scale
    weights = collision_weights(train_data)
    profile_map = deterministic_fold_map(
        train_data["profile_id"].to_numpy(),
        n_splits=min(META_SPLITS, train_data["profile_id"].nunique()),
        seed=SEED + 7000 + outer_fold * 100 + task_index,
    )
    base_rmse = rmse(train_data["target"].to_numpy(), train_base)
    candidate_names = ["Huber"] if not graph else ["Huber", "XGB-stump", "XGB-shallow"]
    candidate_results: list[tuple[float, str, float]] = []
    candidate_oof_corrections: dict[str, np.ndarray] = {}
    for candidate_index, candidate_name in enumerate(candidate_names):
        correction_oof = np.full(len(train_data), np.nan, dtype=float)
        for fold in sorted(set(profile_map.values())):
            validation = train_data["profile_id"].map(profile_map).to_numpy() == fold
            fit = ~validation
            model = make_calibrator(
                candidate_name,
                seed=SEED + outer_fold * 1000 + task_index * 100 + fold * 10 + candidate_index,
            )
            model.fit(x_train[fit], residual[fit], model__sample_weight=weights[fit])
            correction_oof[validation] = model.predict(x_train[validation])
        if np.isnan(correction_oof).any():
            raise RuntimeError(f"Incomplete meta OOF predictions for {endpoint}")
        error = train_data["target"].to_numpy() - train_base
        correction = correction_oof * target_scale
        denominator = float(np.dot(correction, correction))
        candidate_gate = (
            0.0
            if denominator <= 1e-12
            else float(np.clip(np.dot(error, correction) / denominator, 0.0, 1.0))
        )
        candidate_gated = train_base + candidate_gate * correction
        candidate_rmse = rmse(train_data["target"].to_numpy(), candidate_gated)
        relative_gain = (base_rmse - candidate_rmse) / max(base_rmse, 1e-12)
        if relative_gain < MIN_RELATIVE_META_GAIN:
            candidate_gate = 0.0
            candidate_rmse = base_rmse
        candidate_results.append((candidate_rmse, candidate_name, candidate_gate))
        candidate_oof_corrections[candidate_name] = correction

    gated_rmse, selected_name, gate = min(candidate_results, key=lambda item: item[0])
    final_model = make_calibrator(
        selected_name,
        seed=SEED + outer_fold * 1000 + task_index * 100 + 99,
    )
    final_model.fit(x_train, residual, model__sample_weight=weights)
    test_correction = final_model.predict(x_test) * target_scale
    prediction = test_base + gate * test_correction
    train_oof_prediction = train_base + gate * candidate_oof_corrections[selected_name]
    return prediction, train_oof_prediction, gate, base_rmse, gated_rmse, selected_name


def evaluate() -> None:
    observations, common_features, union_features = load_observations()
    prediction_rows: list[dict[str, object]] = []
    weight_rows: list[dict[str, object]] = []
    gate_rows: list[dict[str, object]] = []
    adjacency_rows: list[dict[str, object]] = []

    started_all = time.perf_counter()
    for outer_fold in range(1, OUTER_SPLITS + 1):
        started_fold = time.perf_counter()
        outer_train_all = observations.loc[observations["fold"] != outer_fold].reset_index(drop=True)
        outer_test_all = observations.loc[observations["fold"] == outer_fold].reset_index(drop=True)
        train_context = np.zeros((len(outer_train_all), len(ENDPOINT_ORDER)), dtype=float)
        test_context = np.zeros((len(outer_test_all), len(ENDPOINT_ORDER)), dtype=float)
        xgb_common_test = np.zeros_like(test_context)
        target_mean = np.zeros(len(ENDPOINT_ORDER), dtype=float)
        target_scale = np.zeros(len(ENDPOINT_ORDER), dtype=float)

        for task_index, endpoint in enumerate(ENDPOINT_ORDER):
            endpoint_train = outer_train_all.loc[outer_train_all["endpoint"] == endpoint]
            target_mean[task_index] = float(endpoint_train["target"].mean())
            target_scale[task_index] = max(float(endpoint_train["target"].std(ddof=1)), 1e-12)
            train_column, test_column, _, endpoint_weights, xgb_test = fit_endpoint_experts(
                endpoint,
                outer_fold,
                outer_train_all,
                outer_test_all,
                common_features,
                union_features,
            )
            train_context[:, task_index] = train_column
            test_context[:, task_index] = test_column
            xgb_common_test[:, task_index] = xgb_test
            weight_rows.extend(endpoint_weights)
            print(f"outer {outer_fold} experts {endpoint} complete", flush=True)

        adjacency, overlap = learn_task_graph(
            outer_train_all, train_context, target_mean, target_scale
        )
        train_z = standardized_context(train_context, target_mean, target_scale)
        test_z = standardized_context(test_context, target_mean, target_scale)
        for i, source in enumerate(ENDPOINT_ORDER):
            for j, target in enumerate(ENDPOINT_ORDER):
                adjacency_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "source": source,
                        "target": target,
                        "weight": float(adjacency[i, j]),
                        "overlap": int(overlap[i, j]),
                    }
                )

        for task_index, endpoint in enumerate(ENDPOINT_ORDER):
            train_mask = outer_train_all["endpoint"].to_numpy() == endpoint
            test_mask = outer_test_all["endpoint"].to_numpy() == endpoint
            if endpoint not in PRIMARY_ENDPOINTS:
                continue
            train_data = outer_train_all.loc[train_mask].reset_index(drop=True)
            test_data = outer_test_all.loc[test_mask].reset_index(drop=True)
            train_base = train_context[train_mask, task_index]
            test_base = test_context[test_mask, task_index]

            independent_pred, independent_train_oof, independent_gate, independent_base_rmse, independent_meta_rmse, independent_name = fit_gated_calibrator(
                endpoint,
                outer_fold,
                train_data,
                test_data,
                train_base,
                test_base,
                train_z[train_mask],
                test_z[test_mask],
                adjacency,
                target_scale[task_index],
                graph=False,
            )
            graph_pred, _graph_train_oof, graph_gate, graph_base_rmse, graph_meta_rmse, graph_name = fit_gated_calibrator(
                endpoint,
                outer_fold,
                train_data,
                test_data,
                independent_train_oof,
                independent_pred,
                train_z[train_mask],
                test_z[test_mask],
                adjacency,
                target_scale[task_index],
                graph=True,
            )
            gate_rows.extend(
                [
                    {
                        "outer_fold": outer_fold,
                        "endpoint": endpoint,
                        "calibrator": "Independent",
                        "gate": independent_gate,
                        "meta_train_base_rmse": independent_base_rmse,
                        "meta_train_gated_rmse": independent_meta_rmse,
                        "selected_residual_model": independent_name,
                    },
                    {
                        "outer_fold": outer_fold,
                        "endpoint": endpoint,
                        "calibrator": "TaskGraph",
                        "gate": graph_gate,
                        "meta_train_base_rmse": graph_base_rmse,
                        "meta_train_gated_rmse": graph_meta_rmse,
                        "selected_residual_model": graph_name,
                    },
                ]
            )
            model_predictions = {
                "XGBoost-common": xgb_common_test[test_mask, task_index],
                "Expert ensemble": test_base,
                "Independent gated": independent_pred,
                "CompostGATE": graph_pred,
            }
            for model_name, values in model_predictions.items():
                for row, prediction in zip(test_data.itertuples(index=False), values):
                    prediction_rows.append(
                        {
                            "outer_fold": outer_fold,
                            "endpoint": endpoint,
                            "model": model_name,
                            "profile_id": int(row.profile_id),
                            "y_true": float(row.target),
                            "y_pred": float(prediction),
                        }
                    )
            print(
                f"outer {outer_fold} calibrators {endpoint} complete "
                f"(ind gate={independent_gate:.2f}, graph gate={graph_gate:.2f})",
                flush=True,
            )

        elapsed = time.perf_counter() - started_fold
        print(f"outer fold {outer_fold} finished in {elapsed:.1f} s", flush=True)

    predictions = pd.DataFrame(prediction_rows)
    weights = pd.DataFrame(weight_rows)
    gates = pd.DataFrame(gate_rows)
    adjacency = pd.DataFrame(adjacency_rows)
    predictions.to_csv(TABLE_ROOT / "compostgate_oof_predictions.csv", index=False)
    weights.to_csv(TABLE_ROOT / "compostgate_expert_weights.csv", index=False)
    gates.to_csv(TABLE_ROOT / "compostgate_transfer_gates.csv", index=False)
    adjacency.to_csv(TABLE_ROOT / "compostgate_task_graph.csv", index=False)

    fold_metric_rows: list[dict[str, object]] = []
    for (fold, endpoint, model), group in predictions.groupby(
        ["outer_fold", "endpoint", "model"], sort=False
    ):
        fold_metric_rows.append(
            {
                "outer_fold": int(fold),
                "endpoint": endpoint,
                "model": model,
                "n": int(len(group)),
                "r2": safe_r2(group["y_true"].to_numpy(), group["y_pred"].to_numpy()),
                "rmse": rmse(group["y_true"].to_numpy(), group["y_pred"].to_numpy()),
                "mae": float(mean_absolute_error(group["y_true"], group["y_pred"])),
            }
        )
    fold_metrics = pd.DataFrame(fold_metric_rows)
    fold_metrics.to_csv(TABLE_ROOT / "compostgate_fold_metrics.csv", index=False)

    overall_rows: list[dict[str, object]] = []
    for (endpoint, model), group in predictions.groupby(["endpoint", "model"], sort=False):
        overall_rows.append(
            {
                "endpoint": endpoint,
                "model": model,
                "n": int(len(group)),
                "r2": safe_r2(group["y_true"].to_numpy(), group["y_pred"].to_numpy()),
                "rmse": rmse(group["y_true"].to_numpy(), group["y_pred"].to_numpy()),
                "mae": float(mean_absolute_error(group["y_true"], group["y_pred"])),
            }
        )
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(TABLE_ROOT / "compostgate_overall_metrics.csv", index=False)

    paired = overall.pivot(index="endpoint", columns="model", values="rmse")
    if {"XGBoost-common", "CompostGATE"}.issubset(paired.columns):
        gain = 100.0 * (
            paired["XGBoost-common"] - paired["CompostGATE"]
        ) / paired["XGBoost-common"]
        gain.rename("rmse_reduction_pct").to_csv(TABLE_ROOT / "compostgate_rmse_gain.csv")

    run_summary = {
        "model_name": "CompostGATE",
        "model_expansion": "gated adaptive task-relational ensemble",
        "primary_endpoints": PRIMARY_ENDPOINTS,
        "auxiliary_endpoints": [
            endpoint for endpoint in ENDPOINT_ORDER if endpoint not in PRIMARY_ENDPOINTS
        ],
        "outer_splits": OUTER_SPLITS,
        "inner_splits": INNER_SPLITS,
        "meta_splits": META_SPLITS,
        "seed": SEED,
        "candidate_experts": [candidate.name for candidate in CANDIDATES],
        "task_graph": "pairwise training-only correlation of standardized cross-fitted expert residuals",
        "edge_minimum_overlap": MIN_EDGE_OVERLAP,
        "edge_shrinkage": EDGE_SHRINKAGE,
        "negative_transfer_control": "cross-fitted analytic gate in [0,1] with minimum relative RMSE gain",
        "collision_control": "Huber residual model weighted by replicate support and inverse target IQR",
        "runtime_s": time.perf_counter() - started_all,
    }
    (TABLE_ROOT / "compostgate_run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nOverall nested OOF metrics")
    print(overall.sort_values(["endpoint", "model"]).to_string(index=False))


if __name__ == "__main__":
    evaluate()
