import numpy as np
import pandas as pd

from pm25_forecast.features import FEATURES, TARGET, build_features, training_rows


def test_every_feature_is_built(daily):
    rows = build_features(daily)
    assert set(FEATURES) <= set(rows.columns)


def test_target_is_next_day_and_lags_look_back(daily):
    rows = build_features(daily)
    row = rows[(rows["province"] == "Bangkok") & (rows["date"] == "2026-01-11")].iloc[0]  # day index 10
    assert row[TARGET] == 11  # PM2.5 on the following day
    assert row["pm_lag0"] == 10 and row["pm_lag1"] == 9 and row["pm_lag6"] == 4
    assert row["pm_mean3"] == 9  # mean of 8, 9, 10
    assert row["target_date"] == pd.Timestamp("2026-01-12")


def test_weather_features_use_tomorrow_forecast(daily):
    rows = build_features(daily)
    row = rows[(rows["province"] == "Bangkok") & (rows["date"] == "2026-01-11")].iloc[0]
    assert row["precip_next"] == 11 and row["precip_today"] == 10


def test_no_leakage_between_provinces(daily):
    rows = build_features(daily)
    phuket = rows[rows["province"] == "Phuket"]
    assert phuket["pm_lag6"].dropna().min() >= 100  # never borrows Bangkok values


def test_pm_features_ignore_the_future(daily):
    """Changing PM2.5 after day D must not change any PM feature of day D."""
    changed = daily.copy()
    later = changed["date"] > "2026-01-11"
    changed.loc[later, "pm25"] = 999.0
    pm_features = [f for f in FEATURES if f.startswith("pm_")]
    pick = lambda frame: build_features(frame).query("date == '2026-01-11'")[pm_features].to_numpy()  # noqa: E731
    np.testing.assert_array_equal(pick(daily), pick(changed))


def test_training_rows_drop_incomplete_history(daily):
    rows = training_rows(daily)
    assert rows[TARGET].notna().all()
    assert rows["date"].min() == pd.Timestamp("2026-01-07")  # needs 6 days of lags
    assert rows["date"].max() == pd.Timestamp("2026-01-29")  # last day has no target
