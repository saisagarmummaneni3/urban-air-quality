"""Urban Air Quality Intelligence System: the dashboard."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from airq import analysis, config, forecast
from airq.aqi import category

st.set_page_config(page_title="Urban Air Quality", layout="wide")

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
HUES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CITY_COLOR = dict(zip(config.CITIES, HUES))  # a city keeps its colour everywhere
BLUES = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DIVERGING = [[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SOURCES = {
    "open-meteo": "Source: CAMS global model via Open-Meteo. These are modelled values for the "
                  "area around each city, not readings from ground stations.",
    "station": "Source: ground-station measurements from your CSV. Weather from Open-Meteo.",
}


def show(fig, height=380, **layout):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        font=dict(family="system-ui, 'Segoe UI', sans-serif", color=INK, size=13),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.12, x=0, title=None),
        hoverlabel=dict(bgcolor="white"), **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def heatmap(table, colors, label, digits=0, **scale):
    fig = go.Figure(go.Heatmap(
        z=table.to_numpy(dtype=float), x=list(table.columns), y=list(table.index),
        colorscale=colors, xgap=2, ygap=2, texttemplate=f"%{{z:.{digits}f}}",
        hovertemplate="%{y}, %{x}: %{z:.2f}<extra></extra>",
        colorbar=dict(title=label, thickness=12), **scale))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


@st.cache_data
def load(modified):  # `modified` makes the cache refresh after each pipeline run
    daily = pd.read_csv(config.DAILY_FILE, parse_dates=["date"])
    dates = ["date", "target_date"]
    return (daily, pd.read_csv(config.BACKTEST_FILE, parse_dates=dates),
            pd.read_csv(config.FORECAST_FILE, parse_dates=dates))


st.title("Urban Air Quality Intelligence System")
needed = [config.DAILY_FILE, config.BACKTEST_FILE, config.FORECAST_FILE, config.META_FILE]
if not all(f.exists() for f in needed):
    st.info("No data yet. Run `python run_pipeline.py` in the terminal, then refresh this page.")
    st.stop()

daily, results, upcoming = load(max(f.stat().st_mtime for f in needed))
source = json.loads(config.META_FILE.read_text(encoding="utf-8"))["source"]
if source == "demo":
    st.warning("Simulated demo data. These are not real measurements.")
else:
    st.caption(SOURCES[source])

# ---------- filters ----------
all_cities = [c for c in config.CITIES if c in set(daily["city"])]
c1, c2, c3 = st.columns([3, 1.3, 2])
cities = c1.multiselect("Cities", all_cities, default=all_cities)
pollutant = c2.selectbox("Pollutant", list(config.POLLUTANTS), format_func=config.POLLUTANTS.get)
low, high = daily["date"].min().date(), daily["date"].max().date()
period = c3.date_input("Period", (low, high), min_value=low, max_value=high)
if not cities or len(period) != 2:
    st.info("Choose at least one city, and both a start and an end date.")
    st.stop()

view = daily[daily["city"].isin(cities)
             & daily["date"].between(pd.Timestamp(period[0]), pd.Timestamp(period[1]))]
if view[pollutant].notna().sum() == 0:
    st.info("There is no data for this selection.")
    st.stop()
label = config.POLLUTANTS[pollutant]
summary = analysis.city_summary(view)
tabs = st.tabs(["Overview", "Trends", "Seasons", "Weather", "Forecast"])

# ---------- overview ----------
with tabs[0]:
    ranked = summary.dropna(subset=[pollutant]).sort_values(pollutant)
    worst, best = ranked.iloc[-1], ranked.iloc[0]
    k = st.columns(4)
    k[0].metric(f"Average {label}", f"{ranked[pollutant].mean():.0f}")
    k[1].metric("Most polluted", worst["city"], f"{worst[pollutant]:.0f} average",
                delta_color="off", delta_arrow="off")
    k[2].metric("Cleanest", best["city"], f"{best[pollutant]:.0f} average",
                delta_color="off", delta_arrow="off")
    k[3].metric("Days above India's PM2.5 limit", f"{summary['days_over_limit'].mean():.0f}%",
                help="Share of days with a 24-hour average above 60 µg/m³, averaged over cities")

    left, right = st.columns(2)
    with left:
        st.subheader("Where pollution is highest")
        size = 14 + 26 * ranked[pollutant] / ranked[pollutant].max()
        fig = go.Figure(go.Scattermap(
            lat=ranked["lat"], lon=ranked["lon"], mode="markers", text=ranked["city"],
            marker=dict(size=size, color=ranked[pollutant], colorscale=BLUES, opacity=0.9,
                        cmin=0, colorbar=dict(title=label, thickness=12)),
            customdata=ranked[[pollutant]],
            hovertemplate="%{text}: %{customdata[0]:.0f}<extra></extra>"))
        show(fig, 440, map=dict(style="open-street-map", zoom=3.4, center=dict(lat=21.5, lon=80)))
    with right:
        st.subheader("City ranking")
        fig = go.Figure(go.Bar(
            x=ranked[pollutant], y=ranked["city"], orientation="h", marker_color=HUES[0],
            text=ranked[pollutant].round().astype(int), textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
        if pollutant in config.STANDARDS:
            fig.add_vline(x=config.STANDARDS[pollutant], line=dict(color=MUTED, dash="dash"),
                          annotation_text="24-hour limit", annotation_position="top")
        show(fig, 440, bargap=0.4, xaxis_title=f"Average {label}")

    st.subheader("Latest day in this period")
    latest = view.dropna(subset=["aqi"]).sort_values("date").groupby("city").tail(1)
    latest = latest.sort_values("aqi", ascending=False)
    names = {"pm2_5": "PM2.5", "pm10": "PM10", "no2": "NO2", "so2": "SO2", "o3_8h": "Ozone", "co_8h": "CO"}
    st.dataframe(pd.DataFrame({
        "City": latest["city"], "Date": latest["date"].dt.strftime("%d %b %Y"),
        "AQI": latest["aqi"].astype(int), "Category": category(latest["aqi"]).astype(str),
        "Main pollutant": latest["main_pollutant"].map(names),
        "PM2.5": latest["pm2_5"].round(1), "PM10": latest["pm10"].round(1),
    }), hide_index=True, width="stretch")

# ---------- trends ----------
with tabs[1]:
    a, b = st.columns([3, 1])
    chosen = a.multiselect("Compare up to four cities", cities, default=cities[:3], max_selections=4)
    window = b.selectbox("Smoothing", [1, 7, 30], index=2,
                         format_func=lambda d: "Daily values" if d == 1 else f"{d}-day average")
    fig = go.Figure()
    for city in chosen:
        s = view[view["city"] == city].set_index("date")[pollutant]
        s = s.rolling(window, min_periods=max(1, window // 2)).mean()
        fig.add_trace(go.Scatter(x=s.index, y=s, name=city, mode="lines",
                                 line=dict(color=CITY_COLOR.get(city, MUTED), width=2),
                                 hovertemplate="%{y:.0f}"))
    if pollutant in config.STANDARDS:
        fig.add_hline(y=config.STANDARDS[pollutant], line=dict(color=MUTED, dash="dash", width=1),
                      annotation_text="24-hour limit", annotation_position="top left")
    show(fig, 440, hovermode="x unified", showlegend=True, yaxis_title=label, yaxis_rangemode="tozero")

    st.subheader("Average by year")
    st.caption("A year that is only partly covered is not comparable with a full one.")
    by_year = view.pivot_table(index="city", columns=view["date"].dt.year, values=pollutant)
    by_year.columns = [str(c) for c in by_year.columns]
    st.dataframe(by_year.round(1), width="stretch")
    st.download_button("Download this data (CSV)", view.to_csv(index=False).encode("utf-8"),
                       "air_quality.csv", "text/csv")

# ---------- seasons ----------
with tabs[2]:
    st.subheader("Average by month, north to south")
    months = analysis.month_table(view, pollutant)
    months.columns = MONTHS
    show(heatmap(months, BLUES, label), 120 + 42 * len(months))

    st.subheader("Average by season")
    st.caption("Winter: Dec to Feb. Pre-monsoon: Mar to May. Monsoon: Jun to Sep. "
               "Post-monsoon: Oct and Nov.")
    show(heatmap(analysis.season_table(view, pollutant), BLUES, label), 120 + 42 * len(cities))

# ---------- weather ----------
with tabs[3]:
    st.subheader(f"How {label.split(' (')[0]} moves with the weather")
    remove = st.toggle("Remove seasonal effect", value=True,
                       help="Compares each day with that city's average for the same month")
    corr = analysis.weather_correlation(view, pollutant, remove)
    corr.columns = [config.WEATHER[c].split(" (")[0] for c in corr.columns]
    show(heatmap(corr, DIVERGING, "Correlation", 2, zmin=-1, zmax=1), 120 + 42 * len(corr))
    st.caption("Spearman correlation. Below zero means pollution falls as that factor rises. "
               "Correlation does not prove that the weather caused the change.")

    a, b = st.columns(2)
    city = a.selectbox("City", cities, key="weather_city")
    factor = b.selectbox("Weather", list(config.WEATHER), index=2, format_func=config.WEATHER.get)
    pts = view[view["city"] == city]
    fig = go.Figure(go.Scatter(
        x=pts[factor], y=pts[pollutant], mode="markers",
        marker=dict(color=HUES[0], size=8, opacity=0.45), text=pts["date"].dt.strftime("%d %b %Y"),
        hovertemplate="%{text}<br>%{x:.1f}, %{y:.0f}<extra></extra>"))
    show(fig, 400, xaxis_title=config.WEATHER[factor], yaxis_title=label)

# ---------- forecast ----------
with tabs[4]:
    st.caption("This tab uses the whole data set, whatever period is selected above.")
    a, b = st.columns(2)
    city = a.selectbox("City", cities, key="forecast_city")
    h = b.selectbox("Days ahead", config.HORIZONS)

    nxt = upcoming[(upcoming["city"] == city) & (upcoming["pollutant"] == pollutant)]
    st.subheader(f"{city}: the three days after {nxt['date'].max():%d %b %Y}")
    for col, (_, row) in zip(st.columns(3), nxt.sort_values("horizon").iterrows()):
        name = f"{row['target_date']:%a %d %b %Y}"
        if pollutant == "aqi":
            name += f": {category(pd.Series([row['predicted']])).iloc[0]}"
        col.metric(name, f"{row['predicted']:.0f}")
        col.caption(f"Likely range {row['low']:.0f} to {row['high']:.0f}")

    st.subheader("Predictions against what happened")
    test = results[(results["city"] == city) & (results["pollutant"] == pollutant)
                   & (results["horizon"] == h)].sort_values("target_date")
    fig = go.Figure()
    for column, name, color in (("actual", "Actual", INK), ("predicted", "Predicted", HUES[0])):
        fig.add_trace(go.Scatter(x=test["target_date"], y=test[column], name=name, mode="lines",
                                 line=dict(color=color, width=2), hovertemplate="%{y:.0f}"))
    show(fig, 400, hovermode="x unified", yaxis_title=label, yaxis_rangemode="tozero")

    st.subheader("Accuracy across all cities")
    scores = forecast.score(results)
    scores = scores[scores["pollutant"] == pollutant]
    table = pd.DataFrame({
        "Days ahead": scores["horizon"], "Average error": scores["mae"].round(1),
        "Error if you guess 'same as today'": scores["baseline_mae"].round(1),
        "Improvement (%)": scores["improvement_pct"].round(1),
        "RMSE": scores["rmse"].round(1),
    })
    if pollutant == "aqi":
        table["Right category (%)"] = scores["category_accuracy_pct"].round(1)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Tested on the last 180 days. Each prediction used only data from before it was made.")
