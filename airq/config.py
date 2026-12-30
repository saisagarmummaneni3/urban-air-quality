"""Project settings. Add or remove cities here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
DAILY_FILE = DATA_DIR / "daily.csv"
BACKTEST_FILE = DATA_DIR / "backtest.csv"
FORECAST_FILE = DATA_DIR / "forecast.csv"
META_FILE = DATA_DIR / "meta.json"

TIMEZONE = "Asia/Kolkata"
DEFAULT_START = "2024-01-01"  # the global air-quality archive begins in August 2022

# city: (latitude, longitude)
CITIES = {
    "Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Kolkata": (22.5726, 88.3639),
    "Chennai": (13.0827, 80.2707),
    "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Nagpur": (21.1458, 79.0882),
    "Lucknow": (26.8467, 80.9462),
}

POLLUTANTS = {"pm2_5": "PM2.5 (µg/m³)", "pm10": "PM10 (µg/m³)", "aqi": "AQI (India)"}

WEATHER = {
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "wind_speed": "Wind speed (km/h)",
    "rain": "Rain (mm)",
    "pressure": "Pressure (hPa)",
}

# India's 24-hour standards (NAAQS 2009), in µg/m³
STANDARDS = {"pm2_5": 60, "pm10": 100}

SEASON_ORDER = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]
SEASONS = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Post-monsoon", 11: "Post-monsoon",
}

HORIZONS = (1, 2, 3)  # days ahead
