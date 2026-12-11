import pytest
from fastapi.testclient import TestClient

from pm25_forecast import api, predict

FAKE = {
    "last_observed_date": "2026-01-27",
    "last_observed_pm25": 20.0,
    "forecasts": [{"date": "2026-01-28", "horizon_days": 1, "pm25": 21.0, "level": "Good",
                   "above_thai_standard": False}],
}


@pytest.fixture
def client(monkeypatch):
    calls = []

    def fake_forecast(province, days):
        calls.append(province)
        return FAKE

    monkeypatch.setattr(predict, "forecast", fake_forecast)
    monkeypatch.setattr(predict, "load_artifact", lambda: {"trained_through": "2025-12-31"})
    api._cache.clear()
    test_client = TestClient(api.app)
    test_client.calls = calls
    return test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_trained_through": "2025-12-31"}


def test_provinces(client):
    names = [p["name"] for p in client.get("/provinces").json()]
    assert len(names) == 12 and "Chiang Mai" in names


@pytest.mark.parametrize("name", ["bangkok", "Chiang Mai", "chiang-mai", "CHIANG_MAI"])
def test_forecast_accepts_name_variants(client, name):
    response = client.get(f"/forecast/{name}")
    assert response.status_code == 200
    assert response.json()["forecasts"][0]["pm25"] == 21.0


def test_unknown_province_is_404(client):
    response = client.get("/forecast/atlantis")
    assert response.status_code == 404
    assert "Bangkok" in response.json()["detail"]


def test_days_is_validated(client):
    assert client.get("/forecast/bangkok?days=9").status_code == 422


def test_results_are_cached(client):
    client.get("/forecast/bangkok")
    client.get("/forecast/bangkok")
    assert client.calls == ["Bangkok"]


def test_upstream_failure_is_503(client, monkeypatch):
    def broken(province, days):
        raise ConnectionError("Open-Meteo down")

    monkeypatch.setattr(predict, "forecast", broken)
    assert client.get("/forecast/phuket").status_code == 503


def test_forecast_all_returns_every_province(client):
    body = client.get("/forecast").json()
    assert [r["province"] for r in body] == list(api.PROVINCES)
