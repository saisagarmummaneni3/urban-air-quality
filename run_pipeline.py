"""Download the data, test the forecast model and save everything the dashboard needs.

    python run_pipeline.py                              modelled data (no key needed)
    python run_pipeline.py --station-csv city_day.csv   ground-station measurements
    python run_pipeline.py --demo                       simulated data, works offline
"""
import argparse
from datetime import date

from airq import config, data, forecast


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=date.fromisoformat,
                   default=date.fromisoformat(config.DEFAULT_START), help="YYYY-MM-DD")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--station-csv", help="path to a city_day.csv style file")
    source.add_argument("--demo", action="store_true", help="use simulated data")
    args = p.parse_args()

    print("1/3  Loading data")
    if args.demo:
        daily, name = data.load_demo(), "demo"
    elif args.station_csv:
        daily, name = data.load_station(args.station_csv), "station"
    else:
        daily, name = data.load_open_meteo(args.start), "open-meteo"
    print(f"     {len(daily):,} city-days, {daily['date'].min():%d %b %Y} "
          f"to {daily['date'].max():%d %b %Y}")

    print("2/3  Testing the forecast on past data (a minute or two)")
    results = forecast.backtest(daily)
    print(forecast.score(results).round(1).to_string(index=False))

    print("3/3  Forecasting the next three days")
    upcoming = forecast.forecast_next(daily, results)

    # Save only once every step has worked, so the files always match each other.
    data.save_daily(daily, name)
    results.to_csv(config.BACKTEST_FILE, index=False)
    upcoming.to_csv(config.FORECAST_FILE, index=False)
    print("Done. Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
