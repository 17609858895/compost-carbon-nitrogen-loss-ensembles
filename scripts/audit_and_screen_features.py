"""Audit heterogeneous endpoint tables and screen information-preserving inputs.

The seven source tables share 20 process descriptors but expose different
initial-state measurements.  This script keeps the raw files immutable,
assigns one configuration-blocked fold to every exact 20-field process
profile, and compares a common-only expert with an endpoint-aware expert on
the same observation units. Records sharing all available predictors within
an endpoint are aggregated to their median outcome. Report count, IQR, minimum
and maximum preserve summaries of repetition and target disagreement.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
TABLE_ROOT = PROJECT_ROOT / "tables"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
TABLE_ROOT.mkdir(parents=True, exist_ok=True)
PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)

SEED = 20260809
N_SPLITS = 5

TARGET_TO_ENDPOINT = {
    "CH4-C loss (%)": "CH4",
    "CO2-C loss (%)": "CO2",
    "N2O-N loss (%)": "N2O",
    "NH3-N loss (%)": "NH3",
    "TC loss (%)": "TC",
    "TN loss (%)": "TN",
    "Final GI (%)": "GI",
}
ENDPOINT_ORDER = ["CH4", "CO2", "N2O", "NH3", "TC", "TN", "GI"]
CATEGORICAL = [
    "Material_Main",
    "Material_2",
    "Material_3",
    "Additive_1",
    "Additive_2",
    "Additive_3",
    "Additive_4",
    "Composting Method",
    "M1_is Enclosed",
    "V1_Ventilation Type",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tables() -> tuple[dict[str, pd.DataFrame], dict[str, Path], list[str]]:
    tables: dict[str, pd.DataFrame] = {}
    paths: dict[str, Path] = {}
    for path in sorted(RAW_ROOT.rglob("*.csv")):
        frame = pd.read_csv(path)
        frame.columns = [str(column).strip() for column in frame.columns]
        target = str(frame.columns[-1])
        if target not in TARGET_TO_ENDPOINT:
            continue
        endpoint = TARGET_TO_ENDPOINT[target]
        tables[endpoint] = frame
        paths[endpoint] = path
    missing = sorted(set(ENDPOINT_ORDER) - set(tables))
    if missing:
        raise FileNotFoundError(f"Missing endpoint tables: {missing}")
    common = set(tables[ENDPOINT_ORDER[0]].columns[:-1])
    for endpoint in ENDPOINT_ORDER[1:]:
        common &= set(tables[endpoint].columns[:-1])
    common_features = sorted(common)
    if len(common_features) != 20:
        raise ValueError(f"Expected 20 common predictors, found {len(common_features)}")
    return tables, paths, common_features


def profile_key(values: tuple[object, ...]) -> tuple[object, ...]:
    return tuple("__NA__" if pd.isna(value) else value for value in values)


def build_observations(
    tables: dict[str, pd.DataFrame], common_features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    union_features = sorted(
        set().union(*(set(frame.columns[:-1]) for frame in tables.values()))
    )
    extra_features = [feature for feature in union_features if feature not in common_features]
    key_to_id: dict[tuple[object, ...], int] = {}
    rows: list[pd.DataFrame] = []
    audit_rows: list[dict[str, object]] = []

    for endpoint in ENDPOINT_ORDER:
        source = tables[endpoint].copy()
        target_name = str(source.columns[-1])
        endpoint_features = list(source.columns[:-1])
        keys = [profile_key(key) for key in source[common_features].itertuples(index=False, name=None)]
        profile_ids = []
        for key in keys:
            if key not in key_to_id:
                key_to_id[key] = len(key_to_id) + 1
            profile_ids.append(key_to_id[key])
        source.insert(0, "profile_id", profile_ids)
        source.insert(1, "endpoint", endpoint)
        source = source.rename(columns={target_name: "target"})
        for feature in union_features:
            if feature not in source:
                source[feature] = np.nan

        group_columns = ["profile_id", "endpoint", *endpoint_features]
        observed = (
            source.groupby(group_columns, dropna=False, as_index=False)
            .agg(
                target=("target", "median"),
                replicate_count=("target", "size"),
                target_iqr=("target", lambda x: float(x.quantile(0.75) - x.quantile(0.25))),
                target_min=("target", "min"),
                target_max=("target", "max"),
            )
        )
        for feature in union_features:
            if feature not in observed:
                observed[feature] = np.nan
        rows.append(
            observed[
                [
                    "profile_id",
                    "endpoint",
                    *union_features,
                    "target",
                    "replicate_count",
                    "target_iqr",
                    "target_min",
                    "target_max",
                ]
            ]
        )
        audit_rows.append(
            {
                "endpoint": endpoint,
                "raw_rows": int(len(source)),
                "unique_full_observations": int(len(observed)),
                "common_profiles": int(observed["profile_id"].nunique()),
                "endpoint_predictors": int(len(endpoint_features)),
                "extra_predictors": " | ".join(
                    feature for feature in endpoint_features if feature not in common_features
                ),
                "replicated_observations": int((observed["replicate_count"] > 1).sum()),
                "conflicting_observations": int((observed["target_max"] > observed["target_min"]).sum()),
            }
        )

    observations = pd.concat(rows, ignore_index=True)
    profile_ids = np.array(sorted(key_to_id.values()))
    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_by_profile: dict[int, int] = {}
    for fold, (_, test_index) in enumerate(splitter.split(profile_ids), start=1):
        for profile_id in profile_ids[test_index]:
            fold_by_profile[int(profile_id)] = fold
    manifest = pd.DataFrame(
        {
            "profile_id": profile_ids,
            "fold": [fold_by_profile[int(profile_id)] for profile_id in profile_ids],
        }
    )
    observations = observations.merge(manifest, on="profile_id", how="left", validate="many_to_one")

    for feature in extra_features:
        observations[f"{feature}__observed"] = observations[feature].notna().astype(int)
    audit = pd.DataFrame(audit_rows)
    return observations, manifest, audit, union_features


def make_model(features: list[str]) -> Pipeline:
    categorical = [feature for feature in CATEGORICAL if feature in features]
    numeric = [feature for feature in features if feature not in categorical]
    preprocessor = ColumnTransformer(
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
    model = XGBRegressor(
        n_estimators=520,
        max_depth=3,
        learning_rate=0.025,
        min_child_weight=3,
        subsample=0.84,
        colsample_bytree=0.84,
        reg_lambda=7.0,
        reg_alpha=0.08,
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=4,
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


def evaluate_feature_sets(
    observations: pd.DataFrame, common_features: list[str], union_features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for endpoint in ENDPOINT_ORDER:
        data = observations.loc[observations["endpoint"] == endpoint].reset_index(drop=True)
        available = [feature for feature in union_features if data[feature].notna().any()]
        feature_sets = {"Common-20": common_features, "Heterogeneous": available}
        for variant, features in feature_sets.items():
            for fold in range(1, N_SPLITS + 1):
                train = data.loc[data["fold"] != fold]
                test = data.loc[data["fold"] == fold]
                estimator = make_model(features)
                estimator.fit(train[features], train["target"].to_numpy())
                pred = estimator.predict(test[features])
                fold_rows.append(
                    {
                        "endpoint": endpoint,
                        "variant": variant,
                        "fold": fold,
                        "n_train": int(len(train)),
                        "n_test": int(len(test)),
                        "r2": float(r2_score(test["target"], pred)) if len(test) > 1 else np.nan,
                        "rmse": float(mean_squared_error(test["target"], pred, squared=False)),
                        "mae": float(mean_absolute_error(test["target"], pred)),
                    }
                )
                for row, value in zip(test.itertuples(index=False), pred):
                    prediction_rows.append(
                        {
                            "endpoint": endpoint,
                            "variant": variant,
                            "fold": fold,
                            "profile_id": int(row.profile_id),
                            "y_true": float(row.target),
                            "y_pred": float(value),
                        }
                    )
            print(f"screened {endpoint:>4s} {variant}", flush=True)
    predictions = pd.DataFrame(prediction_rows)
    folds = pd.DataFrame(fold_rows)
    overall_rows: list[dict[str, object]] = []
    for (endpoint, variant), group in predictions.groupby(["endpoint", "variant"], sort=False):
        overall_rows.append(
            {
                "endpoint": endpoint,
                "variant": variant,
                "n": int(len(group)),
                "r2": float(r2_score(group["y_true"], group["y_pred"])),
                "rmse": float(mean_squared_error(group["y_true"], group["y_pred"], squared=False)),
                "mae": float(mean_absolute_error(group["y_true"], group["y_pred"])),
            }
        )
    overall = pd.DataFrame(overall_rows)
    return predictions, folds, overall


def main() -> None:
    tables, paths, common_features = load_tables()
    observations, manifest, audit, union_features = build_observations(tables, common_features)
    observations.to_csv(PROCESSED_ROOT / "heterogeneous_observations.csv", index=False)
    manifest.to_csv(PROCESSED_ROOT / "configuration_fold_manifest.csv", index=False)
    audit.to_csv(TABLE_ROOT / "data_structure_audit.csv", index=False)
    predictions, folds, overall = evaluate_feature_sets(observations, common_features, union_features)
    predictions.to_csv(TABLE_ROOT / "feature_screen_predictions.csv", index=False)
    folds.to_csv(TABLE_ROOT / "feature_screen_fold_metrics.csv", index=False)
    overall.to_csv(TABLE_ROOT / "feature_screen_overall_metrics.csv", index=False)

    provenance = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "profile_definition": "exact tuple of the 20 predictors shared by all endpoint tables",
        "observation_definition": "endpoint plus all predictors available in that endpoint table",
        "common_features": common_features,
        "union_features": union_features,
        "raw_files": {
            endpoint: {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for endpoint, path in paths.items()
        },
    }
    (TABLE_ROOT / "data_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nFeature screen overall metrics")
    print(overall.sort_values(["endpoint", "variant"]).to_string(index=False))


if __name__ == "__main__":
    main()
