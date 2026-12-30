"""Seasonal, geographical and weather analysis."""
import pandas as pd

from . import config


def city_summary(df):
    """Averages per city, and the share of days above the PM2.5 standard."""
    limit = config.STANDARDS["pm2_5"]
    rows = []
    for city, g in df.groupby("city"):
        pm = g["pm2_5"].dropna()
        rows.append({
            "city": city, "lat": g["lat"].iloc[0], "lon": g["lon"].iloc[0],
            "pm2_5": pm.mean(), "pm10": g["pm10"].mean(), "aqi": g["aqi"].mean(),
            "days_over_limit": (pm > limit).mean() * 100 if len(pm) else float("nan"),
        })
    return pd.DataFrame(rows)


def _north_first(df):
    return df.groupby("city")["lat"].first().sort_values(ascending=False).index


def month_table(df, pollutant):
    """City by month averages. Rows run from north to south."""
    # Average within each year first, so a part-year does not dominate.
    monthly = df.groupby(["city", df["date"].dt.year.rename("year"), "month"])[pollutant].mean()
    table = monthly.groupby(["city", "month"]).mean().unstack("month")
    return table.reindex(index=_north_first(df), columns=range(1, 13))


def season_table(df, pollutant):
    table = df.pivot_table(index="city", columns="season", values=pollutant, aggfunc="mean")
    return table.reindex(index=_north_first(df), columns=config.SEASON_ORDER)


def weather_correlation(df, pollutant, remove_season=True):
    """Spearman correlation of a pollutant with same-day weather, per city.

    Winter is both cold and polluted, which alone creates a strong correlation.
    With remove_season=True each value is compared with its own city-and-month
    average, so what is left is the day-to-day relationship.
    """
    cols = [pollutant, *config.WEATHER]
    data = df[["city", "date", *cols]].copy()
    if remove_season:
        keys = [data["city"], data["date"].dt.to_period("M")]
        data[cols] = data[cols] - data.groupby(keys)[cols].transform("mean")
    result = {
        city: g[cols].corr(method="spearman", min_periods=60)[pollutant].drop(pollutant)
        for city, g in data.groupby("city")
    }
    return pd.DataFrame(result).T
