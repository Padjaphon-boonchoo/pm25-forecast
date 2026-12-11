import pandas as pd

from pm25_forecast.config import THAI_STANDARD
from pm25_forecast.predict import forecast_from_recent


class EchoModel:
    """Predicts today's value plus one, so recursive steps are easy to check."""

    def predict(self, X):
        return (X["pm_lag0"] + 1).to_numpy()


def recent(daily: pd.DataFrame) -> pd.DataFrame:
    frame = daily[daily["province"] == "Bangkok"].copy()
    frame.loc[frame["date"] > "2026-01-27", ["pm25", "pm25_evening"]] = None  # last observed: 27th
    return frame


def test_forecast_steps_from_last_observed_day(daily):
    artifact = {"model": EchoModel(), "features": ["pm_lag0", "province"]}
    result = forecast_from_recent(recent(daily), artifact, days=2)
    assert result["last_observed_date"] == "2026-01-27"
    assert [f["date"] for f in result["forecasts"]] == ["2026-01-28", "2026-01-29"]
    assert [f["pm25"] for f in result["forecasts"]] == [27.0, 28.0]  # second step reuses the first


def test_forecast_stops_without_weather(daily):
    frame = recent(daily)
    frame = frame[frame["date"] <= "2026-01-28"]  # weather forecast only one day ahead
    result = forecast_from_recent(frame, {"model": EchoModel(), "features": ["pm_lag0"]}, days=3)
    assert len(result["forecasts"]) == 1


def test_levels_follow_thai_standard(daily):
    frame = recent(daily)
    frame.loc[frame["date"] == "2026-01-27", "pm25"] = 50.0
    result = forecast_from_recent(frame, {"model": EchoModel(), "features": ["pm_lag0"]}, days=1)
    day = result["forecasts"][0]
    assert day["pm25"] > THAI_STANDARD and day["above_thai_standard"]
    assert day["level"] == "Unhealthy for sensitive groups"
