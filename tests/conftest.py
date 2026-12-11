import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def daily() -> pd.DataFrame:
    """Two provinces, 30 days of synthetic data where PM2.5 on day i equals i (+100 for Phuket)."""
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    frames = []
    for offset, province in [(0, "Bangkok"), (100, "Phuket")]:
        frames.append(pd.DataFrame({
            "province": province, "region": "x", "date": dates,
            "temp": 30.0, "rh": 60.0, "precip": np.arange(30, dtype=float), "wind": 5.0, "wind_dir": 90.0,
            "pressure": 1010.0, "cloud": 20.0, "blh": 500.0,
            "pm25": np.arange(30, dtype=float) + offset, "pm25_evening": np.arange(30, dtype=float) + offset + 0.5,
        }))
    return pd.concat(frames, ignore_index=True)
