"""Produce forecasts from the trained model and the latest data."""

from functools import lru_cache

import joblib
import pandas as pd

from pm25_forecast.config import MODEL_FILE, THAI_STANDARD, band_for
from pm25_forecast.data import fetch_recent
from pm25_forecast.features import build_features


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    return joblib.load(MODEL_FILE)


def forecast_from_recent(recent: pd.DataFrame, artifact: dict, days: int = 2) -> dict:
    """Forecast `days` days after the last day with observed PM2.5.

    Day 1 uses observed data only. Later days feed the previous prediction back in as if
    it had been observed (recursive forecasting), so their error grows with the horizon.
    """
    model, features = artifact["model"], artifact["features"]
    daily = recent.sort_values("date").reset_index(drop=True)
    observed = daily.dropna(subset=["pm25"])
    if observed.empty:
        raise ValueError("no recent PM2.5 observations")
    last_date = observed["date"].max()
    last_value = float(observed.loc[observed["date"] == last_date, "pm25"].iloc[0])

    forecasts = []
    for horizon in range(1, days + 1):
        issue_date = last_date + pd.Timedelta(days=horizon - 1)
        rows = build_features(daily)
        row = rows[rows["date"] == issue_date]
        if row.empty or row[["pm_lag0", "temp_next"]].isna().any(axis=None):
            break  # no PM2.5 for the issue day or no weather forecast for the target day
        value = max(float(model.predict(row[features])[0]), 0.0)
        target_date = issue_date + pd.Timedelta(days=1)
        forecasts.append({
            "date": target_date.date().isoformat(),
            "horizon_days": horizon,
            "pm25": round(value, 1),
            "level": band_for(value),
            "above_thai_standard": value > THAI_STANDARD,
        })
        # Feed the prediction back for the next step.
        mask = daily["date"] == target_date
        daily.loc[mask, ["pm25", "pm25_evening"]] = value

    return {
        "last_observed_date": last_date.date().isoformat(),
        "last_observed_pm25": round(last_value, 1),
        "forecasts": forecasts,
    }


def forecast(province: str, days: int = 2) -> dict:
    return forecast_from_recent(fetch_recent(province), load_artifact(), days)
