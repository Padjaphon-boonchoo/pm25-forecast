"""Train and evaluate next-day PM2.5 models with a strict time-based split.

Run:  uv run pm25-train
"""

import json
from datetime import UTC, datetime
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pm25_forecast.config import (
    DATASET_FILE,
    METRICS_FILE,
    MODEL_DIR,
    MODEL_FILE,
    PREDICTIONS_FILE,
    THAI_STANDARD,
    TRAIN_END,
    VALID_END,
)
from pm25_forecast.features import CATEGORICAL, FEATURES, TARGET, training_rows

SEED = 42
BLH_FEATURES = {"blh_next", "blh_today"}


# ------------------------------------------------------------------ models
def gradient_boosting(log_target: bool, learning_rate: float, max_leaf_nodes: int, l2: float):
    model = HistGradientBoostingRegressor(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, l2_regularization=l2,
        max_iter=2000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=50,
        categorical_features="from_dtype", random_state=SEED,
    )
    if log_target:
        return TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1)
    return model


def ridge(features: list[str]):
    numeric = [f for f in features if f not in CATEGORICAL]
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return TransformedTargetRegressor(make_pipeline(prep, Ridge(alpha=1.0)), func=np.log1p, inverse_func=np.expm1)


# ------------------------------------------------------------------ metrics
def evaluate(y_true: pd.Series, y_pred: np.ndarray, persistence: pd.Series | None = None) -> dict:
    above_true, above_pred = y_true > THAI_STANDARD, y_pred > THAI_STANDARD
    result = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "exceedance_precision": precision_score(above_true, above_pred, zero_division=0),
        "exceedance_recall": recall_score(above_true, above_pred, zero_division=0),
        "exceedance_f1": f1_score(above_true, above_pred, zero_division=0),
    }
    if persistence is not None:  # share of persistence error removed by the model
        result["mae_skill_vs_persistence"] = 1 - result["mae"] / mean_absolute_error(y_true, persistence)
    return {k: round(float(v), 4) for k, v in result.items()}


def climatology(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Average PM2.5 for the same province and calendar month in the training years."""
    table = train.groupby(["province", train["target_date"].dt.month], observed=True)[TARGET].mean()
    keys = zip(rows["province"], rows["target_date"].dt.month, strict=True)
    return np.array([table.get(k, np.nan) for k in keys])


# ------------------------------------------------------------------ main
def split(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = rows[rows["target_date"] <= TRAIN_END]
    valid = rows[(rows["target_date"] > TRAIN_END) & (rows["target_date"] <= VALID_END)]
    test = rows[rows["target_date"] > VALID_END]
    return train, valid, test


def select_model(train: pd.DataFrame, valid: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Small grid over target transform, BLH features and tree settings; pick lowest validation MAE."""
    candidates = []
    no_blh = [f for f in FEATURES if f not in BLH_FEATURES]
    grid = product([True, False], [True, False], [0.03, 0.06], [15, 31], [0.0, 1.0])
    for log_target, use_blh, lr, leaves, l2 in grid:
        features = FEATURES if use_blh else no_blh
        model = gradient_boosting(log_target, lr, leaves, l2).fit(train[features], train[TARGET])
        mae = mean_absolute_error(valid[TARGET], model.predict(valid[features]))
        candidates.append({"log_target": log_target, "use_blh": use_blh, "learning_rate": lr,
                           "max_leaf_nodes": leaves, "l2": l2, "valid_mae": round(mae, 4)})
    candidates.sort(key=lambda c: c["valid_mae"])
    return candidates[0], candidates


def main() -> None:
    daily = pd.read_parquet(DATASET_FILE)
    rows = training_rows(daily)
    train, valid, test = split(rows)
    print(f"Rows  train {len(train):,}  valid {len(valid):,}  test {len(test):,}")

    best, grid = select_model(train, valid)
    print("Best on validation:", best)
    features = FEATURES if best["use_blh"] else [f for f in FEATURES if f not in BLH_FEATURES]

    # Refit on train + validation, then score once on the untouched test period.
    train_full = pd.concat([train, valid])
    final = gradient_boosting(best["log_target"], best["learning_rate"], best["max_leaf_nodes"], best["l2"])
    final.fit(train_full[features], train_full[TARGET])
    linear = ridge(features).fit(train_full[features], train_full[TARGET])

    y, persistence = test[TARGET], test["pm_lag0"]
    predictions = {
        "Persistence (tomorrow = today)": persistence.to_numpy(),
        "7-day average": test["pm_mean7"].to_numpy(),
        "Climatology (province × month)": climatology(train_full, test),
        "Ridge regression": linear.predict(test[features]),
        "Gradient boosting": final.predict(test[features]),
    }
    results = {name: evaluate(y, pred, persistence) for name, pred in predictions.items()}
    for name, r in results.items():
        print(f"  {name:<32} MAE {r['mae']:6.2f}  RMSE {r['rmse']:6.2f}  R² {r['r2']:5.2f}  "
              f"F1>37.5 {r['exceedance_f1']:.2f}")

    by_province = (
        test.assign(error=np.abs(predictions["Gradient boosting"] - y),
                    persistence_error=np.abs(persistence - y))
        .groupby("province", observed=True)[["error", "persistence_error"]].mean().round(2)
        .rename(columns={"error": "model_mae", "persistence_error": "persistence_mae"})
    )

    MODEL_DIR.mkdir(exist_ok=True)
    trained_through = train_full["target_date"].max()
    joblib.dump({"model": final, "features": features, "trained_through": f"{trained_through:%Y-%m-%d}",
                 "params": best}, MODEL_FILE)
    METRICS_FILE.write_text(json.dumps({
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": {"train_end": TRAIN_END, "valid_end": VALID_END,
                  "test_start": f"{test['target_date'].min():%Y-%m-%d}",
                  "test_end": f"{test['target_date'].max():%Y-%m-%d}",
                  "rows": {"train": len(train), "valid": len(valid), "test": len(test)}},
        "selected": best,
        "features": features,
        "test": results,
        "test_by_province": by_province.reset_index().to_dict(orient="records"),
        "grid": grid,
    }, indent=2))
    test[["province", "date", "target_date", TARGET]].assign(
        prediction=predictions["Gradient boosting"], persistence=persistence.to_numpy()
    ).to_parquet(PREDICTIONS_FILE, index=False)
    print(f"Saved model -> {MODEL_FILE}\nSaved metrics -> {METRICS_FILE}")


if __name__ == "__main__":
    main()
