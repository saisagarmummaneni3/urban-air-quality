# Urban Air Quality Intelligence System

Studies PM2.5, PM10 and AQI in eight Indian cities: trends, seasons, geography, links with weather, and a one to three day forecast tested against what actually happened.

## Run it in VS Code

You need Python 3.10 or newer and the VS Code Python extension. Open this folder, then open a terminal (Terminal > New Terminal).

1. Create and activate an environment.

   Windows:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
   Mac or Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   If PowerShell blocks the activate script, choose "Command Prompt" from the terminal's drop-down menu and try again.

2. Install the packages.
   ```
   pip install -r requirements.txt
   ```
3. Download the data and train the model. No API key is needed. If the free API's per-minute limit is reached, the script waits and carries on.
   ```
   python run_pipeline.py
   ```
4. Open the dashboard at http://localhost:8501.
   ```
   streamlit run app.py
   ```

Run step 3 again whenever you want newer data. It downloads only the recent days.

## Choose the data source

| Command | Data |
|---|---|
| `python run_pipeline.py` | CAMS global model, through Open-Meteo |
| `python run_pipeline.py --station-csv city_day.csv` | Ground-station measurements from a CSV |
| `python run_pipeline.py --demo` | Simulated data, for trying the app offline |

**The default data is modelled, not measured.** Its grid is about 45 km wide, so it can differ a lot from a monitor in the city. To compare predictions with real measurements, use `--station-csv`. The "Air Quality Data in India (2015-2020)" data set on Kaggle has a suitable `city_day.csv`. The file needs the columns `City`, `Date`, `PM2.5` and `PM10`, and can also have `NO2`, `SO2`, `O3` and `CO` (CO in mg/m³). Only cities listed in `airq/config.py` are used.

## Files

| File | Purpose |
|---|---|
| `airq/config.py` | Cities, dates and limits. Edit this to add a city |
| `airq/data.py` | Download, cleaning, daily averages |
| `airq/aqi.py` | India's AQI formula |
| `airq/analysis.py` | Season, city and weather analysis |
| `airq/forecast.py` | Forecast model and accuracy test |
| `run_pipeline.py` | Runs everything and saves to `data/` |
| `app.py` | Dashboard |
| `tests/` | Run with `python -m pytest` |

## Method

- **AQI:** CPCB's 2014 breakpoints, using PM2.5, PM10, NO2, SO2, ozone and CO. The highest sub-index is the AQI, and at least three pollutants are required. Ammonia and lead are not included.
- **Weather:** Spearman correlation. The dashboard can compare each day with its own month's average, which removes the effect of winter being both cold and polluted.
- **Forecast:** gradient-boosted trees, using recent pollution, weather up to today, time of year and city.
- **Accuracy test:** the last 180 days are split into 30-day blocks. Each block is predicted by a model trained only on earlier data, then compared with guessing "same as today".

## Limits

- The forecast does not use a weather forecast, so it can miss sudden changes caused by rain or wind.
- "Likely range" is an approximate 80% range, based on past errors.
- Correlation does not prove cause.

## Credits

Air quality: CAMS, through Open-Meteo. Weather: Open-Meteo. Open-Meteo is free for non-commercial use. Map: OpenStreetMap contributors.
