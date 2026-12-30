"""Download, clean and combine air-quality and weather data."""
import json
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from . import config
from .aqi import add_aqi

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"

AIR_VARS = {
    "pm2_5": "pm2_5", "pm10": "pm10", "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2", "ozone": "o3", "carbon_monoxide": "co",
}
WEATHER_VARS = {
    "temperature_2m": "temperature", "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed", "precipitation": "rain",
    "surface_pressure": "pressure",
}
MIN_HOURS = 16  # hours needed for a valid daily average


# ---------- download ----------

def _get(url, params, attempts=5):
    """GET with retries. Waits out the free API's per-minute limit."""
    for attempt in range(attempts):
        last = attempt == attempts - 1
        try:
            r = requests.get(url, params=params, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            if last:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 and not last:
            print("    API rate limit reached, waiting 60 s...")
            time.sleep(60)
        elif r.status_code >= 500 and not last:
            time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")


def _hourly(url, variables, lat, lon, start, end):
    """Hourly data for one place, requested about six months at a time."""
    parts, day = [], start
    while day <= end:
        stop = min(day + timedelta(days=180), end)
        reply = _get(url, {
            "latitude": lat, "longitude": lon, "hourly": ",".join(variables),
            "start_date": day.isoformat(), "end_date": stop.isoformat(),
            "timezone": config.TIMEZONE,
        })
        parts.append(pd.DataFrame(reply["hourly"]))
        day = stop + timedelta(days=1)
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time").rename(columns=variables).astype(float)


def _daily_mean(hourly):
    days = hourly.resample("D")
    return days.mean().where(days.count() >= MIN_HOURS)


def air_to_daily(hourly):
    """24-hour means, plus the highest 8-hour mean for ozone and CO."""
    hourly = hourly.where(hourly >= 0)
    daily = _daily_mean(hourly[["pm2_5", "pm10", "no2", "so2"]])
    eight = hourly[["o3", "co"]].rolling(8, min_periods=6).mean().resample("D").max()
    daily["o3_8h"] = eight["o3"]
    daily["co_8h"] = eight["co"] / 1000  # µg/m³ to mg/m³
    return daily


def weather_to_daily(hourly):
    daily = _daily_mean(hourly)
    daily["rain"] = hourly["rain"].resample("D").sum(min_count=MIN_HOURS)
    return daily


def fetch_weather(city, start, end):
    lat, lon = config.CITIES[city]
    return weather_to_daily(_hourly(WEATHER_URL, WEATHER_VARS, lat, lon, start, end))


def fetch_city(city, start, end):
    lat, lon = config.CITIES[city]
    air = air_to_daily(_hourly(AIR_URL, AIR_VARS, lat, lon, start, end))
    return air.join(fetch_weather(city, start, end), how="left").rename_axis("date")


def update_city(city, start, end):
    """Use the local cache and download only what is missing."""
    lat, lon = config.CITIES[city]
    path = config.CACHE_DIR / f"{city}_{lat}_{lon}.csv"
    old = None
    fetch_from = start
    if path.exists():
        cached = pd.read_csv(path, index_col="date", parse_dates=True)
        if len(cached) and cached.index.min().date() <= start:
            old = cached
            # Refresh the last week too, because recent values get revised.
            fetch_from = max(start, cached.index.max().date() - timedelta(days=7))
    if old is not None and fetch_from > end:
        df = old
    else:
        df = fetch_city(city, fetch_from, end)
        if old is not None:
            df = pd.concat([old[old.index < pd.Timestamp(fetch_from)], df])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
    return df.loc[pd.Timestamp(start):pd.Timestamp(end)]


# ---------- data sources ----------

def load_open_meteo(start, end=None):
    """Modelled data for every city in config.py."""
    end = end or date.today() - timedelta(days=1)
    frames = []
    for city in config.CITIES:
        print(f"  {city}")
        frames.append(update_city(city, start, end).assign(city=city).reset_index())
    return finish(pd.concat(frames, ignore_index=True))


def read_station_csv(path):
    """Read a `city_day.csv` style file of ground-station measurements."""
    raw = pd.read_csv(path)
    names = {"City": "city", "Date": "date", "PM2.5": "pm2_5", "PM10": "pm10",
             "NO2": "no2", "SO2": "so2", "O3": "o3_8h", "CO": "co_8h"}
    missing = {"City", "Date", "PM2.5", "PM10"} - set(raw.columns)
    if missing:
        raise ValueError(f"The CSV is missing these columns: {sorted(missing)}")
    df = raw.rename(columns=names)[[v for k, v in names.items() if k in raw]]
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["city"].isin(config.CITIES)]
    if df.empty:
        raise ValueError("No city in the CSV matches a city in airq/config.py")
    numbers = df.columns.difference(["city", "date"])
    df[numbers] = df[numbers].apply(pd.to_numeric, errors="coerce")
    df[numbers] = df[numbers].where(df[numbers] >= 0)
    return df.groupby(["city", "date"], as_index=False).mean()


def load_station(path):
    """Ground-station measurements, joined to weather for the same days."""
    air = read_station_csv(path)
    frames = []
    for city, g in air.groupby("city"):
        print(f"  weather for {city}")
        weather = fetch_weather(city, g["date"].min().date(), g["date"].max().date())
        frames.append(g.merge(weather.rename_axis("date").reset_index(),
                              on="date", how="left"))
    return finish(pd.concat(frames, ignore_index=True))


def load_demo(days=1000, end=None, seed=7):
    """SIMULATED data, for trying the app offline. Not real measurements."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp(end or date.today()) - pd.Timedelta(days=1),
                          periods=days)
    doy = dates.dayofyear.to_numpy()
    winter = np.cos(2 * np.pi * (doy - 5) / 365.25)
    wet = np.exp(-(((doy - 215) / 40) ** 2))
    frames = []
    for city, (lat, lon) in config.CITIES.items():
        noise = np.zeros(days)
        for i in range(1, days):
            noise[i] = 0.75 * noise[i - 1] + rng.normal(0, 0.18)
        wind = np.clip(9 - 2 * winter + rng.normal(0, 2, days), 1, None)
        rain = rng.gamma(0.6, 14, days) * wet * (rng.random(days) < 0.7)
        level = 3.2 + 0.05 * (lat - 13)
        pm25 = np.exp(level + (0.3 + 0.025 * (lat - 13)) * winter + noise
                      - 0.05 * (wind - 9) - 0.012 * rain)
        frames.append(pd.DataFrame({
            "date": dates, "city": city, "pm2_5": pm25,
            "pm10": pm25 * rng.normal(1.7, 0.12, days),
            "no2": 25 + 8 * winter + rng.normal(0, 4, days),
            "so2": 12 + rng.normal(0, 2, days),
            "o3_8h": 55 + rng.normal(0, 10, days),
            "co_8h": 0.8 + 0.3 * winter + rng.normal(0, 0.1, days),
            "temperature": 27 - (0.4 * (lat - 8)) * winter + rng.normal(0, 1.5, days),
            "humidity": np.clip(55 + 30 * wet + rng.normal(0, 7, days), 10, 100),
            "wind_speed": wind, "rain": rain,
            "pressure": 1000 + 6 * winter + rng.normal(0, 2, days),
        }))
    return finish(pd.concat(frames, ignore_index=True))


# ---------- shared clean-up ----------

def finish(df):
    """One row per city per calendar day, with AQI, season and coordinates."""
    parts = []
    for city, g in df.groupby("city"):
        g = g.set_index("date").sort_index()
        # Keep gaps as empty rows so that "7 days ago" really is 7 days ago.
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), name="date"))
        g["city"] = city
        parts.append(g.reset_index())
    out = add_aqi(pd.concat(parts, ignore_index=True))
    out["month"] = out["date"].dt.month
    out["season"] = out["month"].map(config.SEASONS)
    out["lat"] = out["city"].map(lambda c: config.CITIES[c][0])
    out["lon"] = out["city"].map(lambda c: config.CITIES[c][1])
    return out


def save_daily(df, source):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DAILY_FILE, index=False)
    config.META_FILE.write_text(json.dumps({"source": source}), encoding="utf-8")
