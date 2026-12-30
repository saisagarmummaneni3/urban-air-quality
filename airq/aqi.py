"""India's National Air Quality Index (CPCB, 2014).

Each pollutant is turned into a 0-500 sub-index by linear interpolation between
breakpoints. The AQI is the highest sub-index. CPCB requires at least three
pollutants, one of which must be PM2.5 or PM10.
"""
import numpy as np
import pandas as pd

INDEX_POINTS = [0, 50, 100, 200, 300, 400, 500]

# Concentrations matching INDEX_POINTS: µg/m³, except CO in mg/m³. "Severe" has
# no official upper limit, so the last value extends the scale to 500.
BREAKPOINTS = {
    "pm2_5": [0, 30, 60, 90, 120, 250, 380],
    "pm10": [0, 50, 100, 250, 350, 430, 510],
    "no2": [0, 40, 80, 180, 280, 400, 520],
    "so2": [0, 40, 80, 380, 800, 1600, 2400],
    "o3_8h": [0, 50, 100, 168, 208, 748, 1288],
    "co_8h": [0, 1, 2, 10, 17, 34, 51],
}

CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very poor", "Severe"]


def sub_index(pollutant, concentration):
    """Sub-index for one pollutant. Missing input stays missing."""
    return np.interp(concentration, BREAKPOINTS[pollutant], INDEX_POINTS)


def add_aqi(df):
    """Add `aqi` and `main_pollutant` columns to daily data."""
    df = df.copy()
    subs = pd.DataFrame(
        {p: sub_index(p, df[p].astype(float)) for p in BREAKPOINTS if p in df},
        index=df.index,
    )
    has_pm = subs[[c for c in ("pm2_5", "pm10") if c in subs]].notna().any(axis=1)
    valid = has_pm & (subs.notna().sum(axis=1) >= 3)
    df["aqi"] = subs.max(axis=1).where(valid).round()
    df["main_pollutant"] = None
    if valid.any():
        df["main_pollutant"] = subs[valid].idxmax(axis=1).reindex(df.index)
    return df


def category(aqi):
    """AQI category names for a series of values."""
    return pd.cut(aqi, [-1, 50, 100, 200, 300, 400, np.inf], labels=CATEGORIES)
