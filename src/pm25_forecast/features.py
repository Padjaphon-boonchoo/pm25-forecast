"""Feature engineering shared by training and serving, so the two can never drift apart.

A forecast is issued at the end of day D (the last complete day of PM2.5) for day D+1.
Each row describes day D and the weather forecast for D+1; the target is PM2.5 on D+1.
"""

import numpy as np
import pandas as pd

from pm25_forecast.config import PROVINCES

PM_LAGS = [0, 1, 2, 6]  # PM2.5 on D, D-1, D-2, D-6
TOMORROW_WEATHER = ["temp", "rh", "precip", "wind", "pressure", "cloud", "blh"]
TODAY_WEATHER = ["precip", "wind", "blh"]

CATEGORICAL = ["province"]
FEATURES = (
    [f"pm_lag{k}" for k in PM_LAGS]
    + ["pm_evening", "pm_mean3", "pm_mean7", "pm_std7", "pm_change1"]
    + [f"{c}_next" for c in TOMORROW_WEATHER]
    + ["wind_dir_next_sin", "wind_dir_next_cos"]
    + [f"{c}_today" for c in TODAY_WEATHER]
    + ["pressure_change", "doy_sin", "doy_cos", "weekday_next"]
    + CATEGORICAL
)
TARGET = "target"


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Turn the daily table (province, date, weather, pm25) into one model row per province-day.

    Rows keep `date` (day D), `target_date` (D+1) and `target` (PM2.5 on D+1, NaN when unknown).
    """
    frames = []
    for province, group in daily.groupby("province", sort=False):
        g = group.sort_values("date").set_index("date").asfreq("D")  # make gaps explicit
        pm = g["pm25"]
        out = pd.DataFrame(index=g.index)
        for k in PM_LAGS:
            out[f"pm_lag{k}"] = pm.shift(k)
        out["pm_evening"] = g["pm25_evening"]
        out["pm_mean3"] = pm.rolling(3, min_periods=3).mean()
        out["pm_mean7"] = pm.rolling(7, min_periods=5).mean()
        out["pm_std7"] = pm.rolling(7, min_periods=5).std()
        out["pm_change1"] = pm - pm.shift(1)

        for col in TOMORROW_WEATHER:
            out[f"{col}_next"] = g[col].shift(-1)
        radians = np.deg2rad(g["wind_dir"].shift(-1))
        out["wind_dir_next_sin"], out["wind_dir_next_cos"] = np.sin(radians), np.cos(radians)
        for col in TODAY_WEATHER:
            out[f"{col}_today"] = g[col]
        out["pressure_change"] = g["pressure"].shift(-1) - g["pressure"]

        target_date = out.index + pd.Timedelta(days=1)
        doy = target_date.day_of_year
        out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        out["weekday_next"] = target_date.day_of_week
        out["province"] = province
        out["target_date"] = target_date
        out[TARGET] = pm.shift(-1)
        frames.append(out.reset_index())

    rows = pd.concat(frames, ignore_index=True)
    rows["province"] = pd.Categorical(rows["province"], categories=list(PROVINCES))
    return rows


def training_rows(daily: pd.DataFrame) -> pd.DataFrame:
    """Feature rows with a known target and complete PM2.5 history."""
    rows = build_features(daily)
    return rows.dropna(subset=[TARGET, "pm_lag0", "pm_lag6", "pm_mean7"]).reset_index(drop=True)
