"""Nested-fold-preserving screen of target transforms for nitrogen endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_and_screen_features import load_tables  # noqa: E402
from run_compostgate import Candidate, load_observations  # noqa: E402


def main() -> None:
    observations, common_features, union_features = load_observations()
    rows: list[dict[str, object]] = []
    for endpoint in ["NH3", "TN"]:
        data = observations.loc[observations["endpoint"] == endpoint].reset_index(drop=True)
        available = [feature for feature in union_features if data[feature].notna().any()]
        for view, features in [("common", common_features), ("heterogeneous", available)]:
            for transform in ["raw", "log1p", "asinh"]:
                prediction = np.full(len(data), np.nan)
                for fold in range(1, 6):
                    train = data.loc[data["fold"] != fold]
                    test = data.loc[data["fold"] == fold]
                    base = Candidate("XGBoost", view).make(features, seed=20260809 + fold)
                    if transform == "raw":
                        model = base
                    elif transform == "log1p":
                        model = TransformedTargetRegressor(
                            regressor=base,
                            func=np.log1p,
                            inverse_func=np.expm1,
                            check_inverse=False,
                        )
                    else:
                        model = TransformedTargetRegressor(
                            regressor=base,
                            func=np.arcsinh,
                            inverse_func=np.sinh,
                            check_inverse=False,
                        )
                    model.fit(train[features], train["target"])
                    prediction[test.index] = model.predict(test[features])
                rows.append(
                    {
                        "endpoint": endpoint,
                        "view": view,
                        "transform": transform,
                        "r2": float(r2_score(data["target"], prediction)),
                        "rmse": float(np.sqrt(mean_squared_error(data["target"], prediction))),
                        "mae": float(mean_absolute_error(data["target"], prediction)),
                    }
                )
                print(endpoint, view, transform, rows[-1], flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(PROJECT_ROOT / "tables" / "target_transform_screen.csv", index=False)


if __name__ == "__main__":
    main()
