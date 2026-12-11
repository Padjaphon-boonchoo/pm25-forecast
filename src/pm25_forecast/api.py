"""REST API serving next-day PM2.5 forecasts.

Run:  uv run uvicorn pm25_forecast.api:app --reload
Docs: http://localhost:8000/docs
"""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Query
from pydantic import BaseModel, Field

from pm25_forecast import predict
from pm25_forecast.config import PROVINCES, THAI_STANDARD

CACHE_SECONDS = 30 * 60
_cache: dict[tuple[str, int], tuple[float, dict]] = {}

app = FastAPI(
    title="Thailand PM2.5 Forecast API",
    version="1.0.0",
    description=(
        "Next-day 24-hour mean PM2.5 for 12 Thai provincial capitals, predicted by a gradient-boosted "
        "model from recent PM2.5 and the weather forecast. PM2.5 inputs are CAMS model estimates "
        "from Open-Meteo, not ground-station readings."
    ),
)


class DayForecast(BaseModel):
    date: str = Field(examples=["2026-12-12"])
    horizon_days: int = Field(description="Days after the last observed day", examples=[1])
    pm25: float = Field(description="Predicted 24-hour mean, µg/m³", examples=[31.4])
    level: str = Field(description="Thai AQI band for PM2.5", examples=["Moderate"])
    above_thai_standard: bool = Field(description=f"True when above {THAI_STANDARD} µg/m³")


class ForecastResponse(BaseModel):
    province: str
    region: str
    issued_at: str
    last_observed_date: str
    last_observed_pm25: float
    forecasts: list[DayForecast]


class Health(BaseModel):
    status: str
    model_trained_through: str


class Province(BaseModel):
    name: str
    region: str
    latitude: float
    longitude: float


def _resolve(name: str) -> str:
    lookup = {p.lower().replace(" ", "-"): p for p in PROVINCES}
    key = name.strip().lower().replace(" ", "-").replace("_", "-")
    if key not in lookup:
        raise HTTPException(404, f"Unknown province '{name}'. Choose one of: {', '.join(PROVINCES)}")
    return lookup[key]


def _forecast(province: str, days: int) -> dict:
    key = (province, days)
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
        return hit[1]
    try:
        result = predict.forecast(province, days)
    except Exception as error:  # upstream data service down or incomplete
        raise HTTPException(503, f"Could not fetch input data: {error}") from error
    body = {"province": province, "region": PROVINCES[province][0],
            "issued_at": datetime.now(UTC).isoformat(timespec="seconds"), **result}
    _cache[key] = (time.monotonic(), body)
    return body


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"name": app.title, "docs": "/docs", "example": "/forecast/bangkok"}


@app.get("/health", response_model=Health, tags=["meta"])
def health() -> Health:
    artifact = predict.load_artifact()
    return Health(status="ok", model_trained_through=artifact["trained_through"])


@app.get("/provinces", response_model=list[Province], tags=["meta"])
def provinces() -> list[Province]:
    return [Province(name=n, region=r, latitude=lat, longitude=lon) for n, (r, lat, lon) in PROVINCES.items()]


@app.get("/forecast/{province}", response_model=ForecastResponse, tags=["forecast"])
def forecast_province(
    province: Annotated[str, Path(description="Province name, e.g. `bangkok` or `chiang-mai`")],
    days: Annotated[int, Query(ge=1, le=3, description="How many days ahead")] = 2,
) -> dict:
    return _forecast(_resolve(province), days)


@app.get("/forecast", response_model=list[ForecastResponse], tags=["forecast"])
def forecast_all(days: Annotated[int, Query(ge=1, le=3)] = 1) -> list[dict]:
    with ThreadPoolExecutor(max_workers=6) as pool:  # upstream calls are I/O bound
        return list(pool.map(lambda p: _forecast(p, days), PROVINCES))
