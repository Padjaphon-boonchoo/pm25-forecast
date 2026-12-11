# PM2.5 Forecast API

Next-day PM2.5 forecasts for 12 Thai provincial capitals. A gradient-boosted model trained on four years of air-quality and weather data, served through a REST API with FastAPI and packaged with Docker.

[![CI](https://github.com/Padjaphon-boonchoo/pm25-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/pm25-forecast/actions/workflows/ci.yml)

> Follow-up to [thailand-pm25-dashboard](https://github.com/Padjaphon-boonchoo/thailand-pm25-dashboard), which explores *when* and *where* PM2.5 is worst. This project predicts *what tomorrow will look like*.

## Results

Evaluated on **1 January to 10 December 2026**, a period the model never saw during training or tuning (4,128 province-days).

| Model | MAE (µg/m³) | RMSE | R² | Days above standard: precision / recall |
|---|---:|---:|---:|---:|
| **Gradient boosting** | **2.86** | **4.26** | **0.88** | **0.82 / 0.70** |
| Ridge regression | 3.68 | 6.33 | 0.74 | 0.80 / 0.65 |
| Persistence (tomorrow = today) | 3.78 | 5.69 | 0.79 | 0.73 / 0.73 |
| 7-day average | 4.45 | 6.66 | 0.71 | 0.72 / 0.64 |
| Climatology (province × month) | 5.98 | 8.95 | 0.48 | 0.36 / 0.34 |

- **24% lower error than persistence**, the standard baseline for air quality. The model beats it in every province and every month.
- When it warns that a day will exceed Thailand's standard (37.5 µg/m³), it is right **82%** of the time.

![Forecast vs actual](docs/forecast_vs_actual.png)

Persistence (orange) is always a day late. The model (blue) reacts earlier because it sees the evening trend and tomorrow's weather forecast.

| What drives the forecast | Error by month |
|---|---|
| ![Feature importance](docs/feature_importance.png) | ![Error by month](docs/error_by_month.png) |

Full evaluation: [`notebooks/01_model_evaluation.ipynb`](notebooks/01_model_evaluation.ipynb)

## API

```bash
curl http://localhost:8000/forecast/chiang-mai
```

```json
{
  "province": "Chiang Mai",
  "region": "North",
  "issued_at": "2026-12-11T09:30:38+00:00",
  "last_observed_date": "2026-12-10",
  "last_observed_pm25": 16.8,
  "forecasts": [
    {"date": "2026-12-11", "horizon_days": 1, "pm25": 18.2, "level": "Good", "above_thai_standard": false},
    {"date": "2026-12-12", "horizon_days": 2, "pm25": 17.5, "level": "Good", "above_thai_standard": false}
  ]
}
```

| Endpoint | Description |
|---|---|
| `GET /forecast/{province}?days=1..3` | Forecast for one province (`bangkok`, `chiang-mai`, …) |
| `GET /forecast?days=1..3` | Forecast for all 12 provinces |
| `GET /provinces` | Supported provinces and coordinates |
| `GET /health` | Status and training cut-off of the loaded model |
| `GET /docs` | Interactive OpenAPI documentation |

Responses are cached for 30 minutes. If an upstream data service is down the API returns `503` instead of a stale or partial forecast.

## How it works

```
Open-Meteo air quality (CAMS)  ─┐
                                ├─► daily table ─► features ─► gradient boosting ─► model.joblib
Open-Meteo archived forecasts  ─┘                     ▲                                  │
                                                      │ same code                        ▼
Open-Meteo latest data  ──────────────────────────────┴──────────────────────► FastAPI /forecast
```

**Features** (for a forecast issued at the end of day D, for day D+1):
- PM2.5 history: day D mean, **18:00–23:00 mean**, D-1, D-2, D-6, 3- and 7-day means, 7-day spread, day-to-day change
- Tomorrow's weather *forecast*: temperature, humidity, rain, wind speed and direction, pressure, cloud, boundary-layer height
- Today's rain, wind and boundary-layer height; pressure change
- Season (day of year as sine/cosine), weekday, province

**Design decisions**
- **Time-based split, no shuffling.** Train Aug 2022–Jun 2025, validate Jul–Dec 2025, test 2026. Shuffled cross-validation would leak tomorrow's weather into training and overstate accuracy.
- **Archived weather forecasts, not observations.** Training uses Open-Meteo's historical *forecast* archive, so the model learns from the same kind of imperfect weather input it gets in production.
- **One feature module for training and serving** ([`features.py`](src/pm25_forecast/features.py)), so the two can't drift apart. Tests check that features never look into the future.
- **Model selection on validation only.** A small grid (log target or not, with or without boundary-layer height, tree size, regularisation). The test set was scored once, at the end.
- **Days 2–3 are recursive**: the day-1 prediction is fed back in as if observed, so errors grow with the horizon.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Padjaphon-boonchoo/pm25-forecast.git
cd pm25-forecast
uv sync

uv run pm25-fetch        # download data (~1 min)  -> data/daily.parquet
uv run pm25-train        # train and evaluate (~2 min) -> models/
uv run uvicorn pm25_forecast.api:app --reload   # http://localhost:8000/docs
uv run pytest            # tests
```

With Docker (the trained model is included in the image):

```bash
docker build -t pm25-forecast .
docker run -p 8000:8000 pm25-forecast
```

## Project structure

```
├── src/pm25_forecast/
│   ├── config.py      # provinces, thresholds, split dates
│   ├── data.py        # Open-Meteo clients, daily table
│   ├── features.py    # feature engineering (shared by training and serving)
│   ├── train.py       # baselines, model selection, evaluation
│   ├── predict.py     # recursive multi-day forecasting
│   └── api.py         # FastAPI app
├── tests/             # feature leakage, forecasting logic, API behaviour
├── notebooks/         # model evaluation
├── models/            # trained model + metrics.json
├── Dockerfile
└── .github/workflows/ci.yml   # lint, test, build and smoke-test the image
```

## Limitations

- **The target is a model, not a sensor.** Both inputs and target come from the CAMS model (~40 km grid) via Open-Meteo, because long ground-station histories for Thailand are not openly available through an API. The next step is to retrain on Air4Thai station data (for example via OpenAQ).
- **Boundary-layer height** is only archived from September 2024, so the model saw it for under a third of the training data.
- **One test year.** 2026 had a milder dry season than 2023; accuracy in a severe year may differ.
- Forecasts beyond day 1 were not evaluated separately.

## Tech stack

Python 3.12 · pandas · scikit-learn · FastAPI · Pydantic · Docker · GitHub Actions · pytest · Ruff · uv

---

Made by **Padjaphon Boonchoo** · [GitHub](https://github.com/Padjaphon-boonchoo)
