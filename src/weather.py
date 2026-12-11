"""Hourly observed Boston weather from Open-Meteo (ERA5 archive).

With a 5-minute lead, the current weather is genuinely known at prediction time,
so observed weather is a fair feature here (unlike a day-ahead forecast).
Source: https://open-meteo.com/en/docs/historical-weather-api
Usage:  python -m src.weather  ->  data/weather_hourly.csv
"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]


def main(start="2025-01-01", end="2026-11-30"):
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params=dict(
        latitude=42.3555, longitude=-71.0605, start_date=start, end_date=end, timezone="America/New_York",
        hourly="temperature_2m,precipitation,snowfall,wind_speed_10m"))
    r.raise_for_status()
    w = pd.DataFrame(r.json()["hourly"]).rename(columns={
        "temperature_2m": "temp_c", "precipitation": "precip_mm", "snowfall": "snow_cm", "wind_speed_10m": "wind_kmh"})
    w["time"] = pd.to_datetime(w["time"])
    w = w.drop_duplicates("time").set_index("time").interpolate(limit=3).reset_index()
    w.to_csv(ROOT / "data" / "weather_hourly.csv", index=False)
    print(f"{len(w)} hours, missing values: {int(w.isna().sum().sum())}")


if __name__ == "__main__":
    main()
