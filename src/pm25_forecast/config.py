"""Project settings: provinces, thresholds, paths and data split dates."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATASET_FILE = DATA_DIR / "daily.parquet"
MODEL_FILE = MODEL_DIR / "model.joblib"
METRICS_FILE = MODEL_DIR / "metrics.json"
PREDICTIONS_FILE = MODEL_DIR / "test_predictions.parquet"

TIMEZONE = "Asia/Bangkok"
HISTORY_START = "2022-08-01"  # earliest date of the CAMS global PM2.5 archive on Open-Meteo

# Province -> (region, latitude, longitude) of the provincial capital.
PROVINCES: dict[str, tuple[str, float, float]] = {
    "Bangkok": ("Central", 13.7563, 100.5018),
    "Chiang Mai": ("North", 18.7883, 98.9853),
    "Chiang Rai": ("North", 19.9105, 99.8406),
    "Nan": ("North", 18.7756, 100.7730),
    "Phitsanulok": ("North", 16.8211, 100.2659),
    "Khon Kaen": ("Northeast", 16.4419, 102.8360),
    "Nakhon Ratchasima": ("Northeast", 14.9799, 102.0978),
    "Ubon Ratchathani": ("Northeast", 15.2287, 104.8564),
    "Chonburi": ("East", 13.3611, 100.9847),
    "Rayong": ("East", 12.6814, 101.2816),
    "Songkhla": ("South", 7.0084, 100.4747),
    "Phuket": ("South", 7.8804, 98.3923),
}

THAI_STANDARD = 37.5  # µg/m³, 24-hour mean
WHO_GUIDELINE = 15.0

# Time-based split: never train on the future.
TRAIN_END = "2025-06-30"
VALID_END = "2025-12-31"  # test set = everything after this date

# Thai AQI bands for 24-hour PM2.5 (Pollution Control Department, 2023): (upper bound, label).
THAI_BANDS: list[tuple[float, str]] = [
    (15.0, "Very good"),
    (25.0, "Good"),
    (37.5, "Moderate"),
    (75.0, "Unhealthy for sensitive groups"),
    (float("inf"), "Unhealthy"),
]


def band_for(pm25: float) -> str:
    return next(label for upper, label in THAI_BANDS if pm25 <= upper)
