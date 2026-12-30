"""Forecast PM2.5, PM10 and AQI one to three days ahead.

Every feature is known at the end of the day the forecast is made, so nothing
from the future leaks in. Accuracy is measured by walking forward in time:
train on the past, predict the next month, move on, repeat.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config
from .aqi import category

TARGETS = list(config.POLLUTANTS)


def build_features(df):
    """One row of features per city and day."""
    parts = []
    for _, g in df.sort_values(["city", "date"]).groupby("city"):
        f = g[["city", "date"]].copy()
        for col in TARGETS:
            s = np.log1p(g[col])
            for lag in (0, 1, 2, 6):
                f[f"{col}_lag{lag}"] = s.shift(lag)
            for window in (3, 7, 14):
                f[f"{col}_mean{window}"] = s.rolling(window, min_periods=2).mean()
        for col in config.WEATHER:
            f[col] = g[col]
            f[f"{col}_change"] = g[col].diff()
        parts.append(f)
    features = pd.concat(parts).sort_index()
    codes = {city: i for i, city in enumerate(sorted(features["city"].unique()))}
    features["city_code"] = features["city"].map(codes)
    return features


def make_xy(df, features, target, horizon):
    """Features on day t, paired with the target's value on day t + horizon."""
    X = features.copy()
    X["target_date"] = X["date"] + pd.Timedelta(days=horizon)
    angle = 2 * np.pi * X["target_date"].dt.dayofyear / 365.25
    X["year_sin"], X["year_cos"] = np.sin(angle), np.cos(angle)
    X["weekday"] = X["target_date"].dt.dayofweek
    actual = df[["city", "date", target]].rename(
        columns={"date": "target_date", target: "actual"})
    now = df[["city", "date", target]].rename(columns={target: "persistence"})
    X = X.merge(actual, on=["city", "target_date"], how="left")
    return X.merge(now, on=["city", "date"], how="left")


NOT_FEATURES = ["city", "date", "target_date", "actual", "persistence"]


def _fit(rows):
    X = rows.drop(columns=NOT_FEATURES)
    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=1.0, categorical_features=[X.columns.get_loc("city_code")],
        random_state=0,
    )
    return model.fit(X, np.log1p(rows["actual"]))


def _predict(model, rows):
    out = np.expm1(model.predict(rows.drop(columns=NOT_FEATURES)))
    return np.clip(out, 0, None)


def backtest(df, test_days=180, step=30, min_train_days=200):
    """Predictions for the last `test_days`, each made using only earlier data."""
    features = build_features(df)
    last, first = df["date"].max(), df["date"].min()
    begin = last - pd.Timedelta(days=test_days - 1)
    if (begin - first).days < min_train_days:
        raise ValueError(
            f"Not enough history: need at least {test_days + min_train_days} days, "
            f"found {(last - first).days + 1}. Use an earlier --start date.")
    results = []
    for target in TARGETS:
        for h in config.HORIZONS:
            data = make_xy(df, features, target, h).dropna(subset=["actual", "persistence"])
            fold = begin
            while fold <= last:
                fold_end = fold + pd.Timedelta(days=step)
                # A forecast in this fold is made on or after `fold`, so training
                # may only use outcomes already seen before then.
                train = data[data["target_date"] < fold]
                test = data[(data["date"] >= fold) & (data["date"] < fold_end)]
                if len(test) and len(train) >= 100:
                    out = test[["city", "date", "target_date", "actual", "persistence"]].copy()
                    out["predicted"] = _predict(_fit(train), test)
                    results.append(out.assign(pollutant=target, horizon=h))
                fold = fold_end
    if not results:
        raise ValueError("Not enough valid rows to test the forecast.")
    return pd.concat(results, ignore_index=True)


def score(results):
    """Model error next to the 'same as today' baseline."""
    rows = []
    for (pollutant, h), g in results.groupby(["pollutant", "horizon"], sort=False):
        error, base = g["predicted"] - g["actual"], g["persistence"] - g["actual"]
        mae, base_mae = error.abs().mean(), base.abs().mean()
        row = {
            "pollutant": pollutant, "horizon": h, "n": len(g),
            "mae": mae, "baseline_mae": base_mae,
            "improvement_pct": (1 - mae / base_mae) * 100 if base_mae else np.nan,
            "rmse": np.sqrt((error ** 2).mean()),
            "bias": error.mean(),
        }
        if pollutant == "aqi":
            match = category(g["predicted"]).astype(str) == category(g["actual"]).astype(str)
            row["category_accuracy_pct"] = match.mean() * 100
        rows.append(row)
    return pd.DataFrame(rows)


def forecast_next(df, results):
    """Forecast from each city's latest day, with an approximate 80% range.

    The range comes from how far off the backtest was for that city and horizon.
    """
    features = build_features(df)
    out = []
    for target in TARGETS:
        for h in config.HORIZONS:
            data = make_xy(df, features, target, h)
            model = _fit(data.dropna(subset=["actual"]))
            usable = data.dropna(subset=["persistence"])
            now = usable.loc[usable.groupby("city")["date"].idxmax()]
            pred = now[["city", "date", "target_date"]].copy()
            pred["predicted"] = _predict(model, now)
            past = results[(results["pollutant"] == target) & (results["horizon"] == h)]
            ratio = (past["actual"] + 1) / (past["predicted"] + 1)
            for name, q in (("low", 0.1), ("high", 0.9)):
                factor = ratio.groupby(past["city"]).quantile(q)
                scale = pred["city"].map(factor).fillna(ratio.quantile(q))
                pred[name] = ((pred["predicted"] + 1) * scale - 1).clip(lower=0)
            if target == "aqi":
                pred[["predicted", "low", "high"]] = pred[["predicted", "low", "high"]].clip(upper=500)
            out.append(pred.assign(pollutant=target, horizon=h))
    return pd.concat(out, ignore_index=True)
