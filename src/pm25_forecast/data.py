"""Download PM2.5 and weather data from Open-Meteo and build the daily training table.

Run:  uv run pm25-fetch
"""

import time
from datetime import date, timedelta

import pandas as pd
import requests

from pm25_forecast.config import DATA_DIR, DATASET_FILE, HISTORY_START, PROVINCES, TIMEZONE

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
# Archived weather *forecasts* (not reanalysis), so training features look like what the
# model will see in production, when only a forecast of tomorrow's weather exists.
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_WEATHER = {
    "temperature_2m_mean": "temp",
    "relative_humidity_2m_mean": "rh",
    "precipitation_sum": "precip",
    "wind_speed_10m_mean": "wind",
    "wind_direction_10m_dominant": "wind_dir",
    "surface_pressure_mean": "pressure",
    "cloud_cover_mean": "cloud",
}
WEATHER_COLUMNS = [*DAILY_WEATHER.values(), "blh"]
MIN_HOURS_PER_DAY = 18


def _get(url: str, params: dict, retries: int = 5) -> dict:
    """GET with simple back-off for rate limits and transient server errors."""
    for attempt in range(retries):
        response = requests.get(url, params=params, timeout=120)
        if response.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
            time.sleep(10 * (attempt + 1))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("unreachable")


def _location(province: str) -> dict:
    _, lat, lon = PROVINCES[province]
    return {"latitude": lat, "longitude": lon, "timezone": TIMEZONE}


def _daily_mean(times: list[str], values: list[float | None], name: str) -> pd.DataFrame:
    hourly = pd.DataFrame({"time": pd.to_datetime(times), name: values}).dropna()
    grouped = hourly.groupby(hourly["time"].dt.normalize())[name]
    daily = grouped.agg(["mean", "count"])
    daily = daily[daily["count"] >= MIN_HOURS_PER_DAY]
    return daily["mean"].rename(name).rename_axis("date").reset_index()


def fetch_pm25(province: str, start: str, end: str) -> pd.DataFrame:
    """Daily PM2.5 (µg/m³) for one province, from the CAMS model via Open-Meteo.

    `pm25` is the 24-hour mean; `pm25_evening` is the 18:00–23:00 mean, the most recent
    signal available when a forecast for the next day is issued.
    """
    payload = _get(AIR_QUALITY_URL, {**_location(province), "hourly": "pm2_5",
                                     "start_date": start, "end_date": end})
    times, values = payload["hourly"]["time"], payload["hourly"]["pm2_5"]
    daily = _daily_mean(times, values, "pm25")
    hourly = pd.DataFrame({"time": pd.to_datetime(times), "pm": values}).dropna()
    evening = hourly[hourly["time"].dt.hour >= 18]
    evening = evening.groupby(evening["time"].dt.normalize())["pm"].agg(["mean", "count"])
    evening = evening.loc[evening["count"] >= 5, "mean"].rename("pm25_evening").rename_axis("date")
    return daily.merge(evening.reset_index(), on="date", how="left")


def _weather_frame(payload: dict) -> pd.DataFrame:
    daily = pd.DataFrame(payload["daily"]).rename(columns={"time": "date", **DAILY_WEATHER})
    daily["date"] = pd.to_datetime(daily["date"])
    blh = _daily_mean(payload["hourly"]["time"], payload["hourly"]["boundary_layer_height"], "blh")
    return daily.merge(blh, on="date", how="left")


def fetch_weather_history(province: str, start: str, end: str) -> pd.DataFrame:
    params = {**_location(province), "start_date": start, "end_date": end,
              "daily": ",".join(DAILY_WEATHER), "hourly": "boundary_layer_height"}
    return _weather_frame(_get(HISTORICAL_FORECAST_URL, params))


def fetch_weather_forecast(province: str, past_days: int = 14, forecast_days: int = 3) -> pd.DataFrame:
    params = {**_location(province), "past_days": past_days, "forecast_days": forecast_days,
              "daily": ",".join(DAILY_WEATHER), "hourly": "boundary_layer_height"}
    return _weather_frame(_get(FORECAST_URL, params))


def build_dataset(start: str = HISTORY_START, end: str | None = None) -> pd.DataFrame:
    """One row per province and day: daily PM2.5 plus that day's weather."""
    end = end or (date.today() - timedelta(days=1)).isoformat()
    frames = []
    for province in PROVINCES:
        pm = fetch_pm25(province, start, end)
        weather = fetch_weather_history(province, start, end)
        frame = weather.merge(pm, on="date", how="left")
        frame.insert(0, "province", province)
        frame.insert(1, "region", PROVINCES[province][0])
        frames.append(frame)
        print(f"  {province:<18} {len(frame):>5} days, {frame['pm25'].notna().sum():>5} with PM2.5")
        time.sleep(2)  # stay well inside Open-Meteo's free-tier rate limit
    return pd.concat(frames, ignore_index=True).sort_values(["province", "date"], ignore_index=True)


def fetch_recent(province: str, days: int = 14) -> pd.DataFrame:
    """Recent complete days of PM2.5 plus weather from `days` ago up to two days ahead.

    PM2.5 stops at yesterday (Bangkok time), the last complete day.
    """
    yesterday = (pd.Timestamp.now(tz=TIMEZONE) - pd.Timedelta(days=1)).date()
    start = (yesterday - timedelta(days=days)).isoformat()
    pm = fetch_pm25(province, start, yesterday.isoformat())
    weather = fetch_weather_forecast(province, past_days=days + 1, forecast_days=3)
    frame = weather.merge(pm, on="date", how="left")
    frame.insert(0, "province", province)
    frame.insert(1, "region", PROVINCES[province][0])
    return frame


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    print("Downloading PM2.5 and weather for each province…")
    dataset = build_dataset()
    dataset.to_parquet(DATASET_FILE, index=False)
    print(f"Saved {len(dataset):,} rows ({dataset['date'].min():%Y-%m-%d} to "
          f"{dataset['date'].max():%Y-%m-%d}) -> {DATASET_FILE}")


if __name__ == "__main__":
    main()
