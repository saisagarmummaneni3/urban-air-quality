from datetime import date

import numpy as np
import pandas as pd
import pytest

from airq import analysis, aqi, config, data, forecast


@pytest.fixture(scope="module")
def demo():
    return data.load_demo(days=460, end="2026-06-01")


def fake_api(url, params, attempts=5):
    """Same layout as a real Open-Meteo reply."""
    times = pd.date_range(params["start_date"], params["end_date"] + " 23:00", freq="h")
    hourly = {"time": times.strftime("%Y-%m-%dT%H:%M").tolist()}
    for v in params["hourly"].split(","):
        hourly[v] = [2000.0 if v == "carbon_monoxide" else 45.0] * len(times)
    return {"hourly": hourly}


def test_sub_index_matches_cpcb_example():
    assert aqi.sub_index("pm2_5", 45) == 75
    assert aqi.sub_index("pm2_5", 60) == 100
    assert aqi.sub_index("pm10", 9999) == 500


def test_aqi_needs_three_pollutants():
    df = pd.DataFrame({"pm2_5": [45, 45, np.nan], "pm10": [50, 50, np.nan],
                       "no2": [10, np.nan, 10], "so2": [np.nan, np.nan, 10],
                       "o3_8h": [np.nan, np.nan, 10]})
    out = aqi.add_aqi(df)
    assert out["aqi"].iloc[0] == 75 and out["main_pollutant"].iloc[0] == "pm2_5"
    assert out["aqi"].iloc[1:].isna().all()


def test_categories():
    got = list(aqi.category(pd.Series([50, 51, 200, 301, 450])))
    assert got == ["Good", "Satisfactory", "Moderate", "Very poor", "Severe"]


def test_download_units_and_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(data, "_get", lambda u, p, **k: calls.append(p) or fake_api(u, p))
    df = data.update_city("Delhi", date(2025, 1, 1), date(2025, 12, 31))
    assert len(df) == 365 and df.index.is_unique
    assert df["co_8h"].iloc[5] == 2.0       # µg/m³ became mg/m³
    assert df["rain"].iloc[5] == 45.0 * 24  # rain is a sum, not a mean
    calls.clear()
    df = data.update_city("Delhi", date(2025, 1, 1), date(2026, 1, 3))
    assert len(df) == 368 and df.index.is_unique
    assert min(c["start_date"] for c in calls) == "2025-12-24"


def test_station_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "_get", fake_api)
    path = tmp_path / "city_day.csv"
    pd.DataFrame({"City": ["Delhi", "Delhi", "Nowhere"],
                  "Date": ["2020-01-01", "2020-01-03", "2020-01-01"],
                  "PM2.5": [45, 60, 1], "PM10": [50, 50, 1], "NO2": [10, 10, 1],
                  "CO": [0.5, 0.5, 1]}).to_csv(path, index=False)
    df = data.load_station(path)
    assert len(df) == 3 and set(df["city"]) == {"Delhi"}  # the gap stays, as an empty day
    assert df["aqi"].iloc[0] == 75 and np.isnan(df["aqi"].iloc[1])


def test_seasonal_confounding_is_removed():
    days = pd.date_range("2024-01-01", periods=730)
    rng = np.random.default_rng(0)
    winter = np.cos(2 * np.pi * days.dayofyear / 365)
    df = pd.DataFrame({"city": "Delhi", "date": days,
                       "pm2_5": 100 + 50 * winter + rng.normal(0, 20, 730)})
    for w in config.WEATHER:
        df[w] = rng.normal(0, 1, 730)
    df["temperature"] = 25 - 10 * winter + rng.normal(0, 4, 730)
    raw = analysis.weather_correlation(df, "pm2_5", False).loc["Delhi", "temperature"]
    clean = analysis.weather_correlation(df, "pm2_5", True).loc["Delhi", "temperature"]
    assert raw < -0.5 and abs(clean) < 0.15


def test_features_ignore_the_future(demo):
    cut = demo["date"].min() + pd.Timedelta(days=100)
    changed = demo.copy()
    numbers = [*config.POLLUTANTS, *config.WEATHER]
    changed.loc[changed["date"] > cut, numbers] *= 5
    a, b = forecast.build_features(demo), forecast.build_features(changed)
    past = demo["date"] <= cut
    pd.testing.assert_frame_equal(a[past], b[past])


def test_backtest_pairs_and_forecast(demo):
    results = forecast.backtest(demo, test_days=60, step=30)
    truth = demo.set_index(["city", "date"])["pm2_5"]
    sample = results[results["pollutant"] == "pm2_5"].iloc[::50]
    for _, r in sample.iterrows():
        assert r["actual"] == pytest.approx(truth[r["city"], r["target_date"]])
        assert (r["target_date"] - r["date"]).days == r["horizon"]
    upcoming = forecast.forecast_next(demo, results)
    assert len(upcoming) == len(config.CITIES) * 9
    assert (upcoming["target_date"] > demo["date"].max()).all()
    assert (upcoming["low"] <= upcoming["high"]).all()


def test_short_history_is_explained():
    with pytest.raises(ValueError, match="Not enough history"):
        forecast.backtest(data.load_demo(days=100))
