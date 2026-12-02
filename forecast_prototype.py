
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "air_quality_data.csv"

SENSORS = ["temperature", "humidity", "mq135", "dust"]


def create_forecast(horizon_minutes=120):
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Sensor data file not found: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)
    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="coerce"
    )

    for sensor in SENSORS:
        data[sensor] = pd.to_numeric(data[sensor], errors="coerce")

    data = (
        data.dropna(subset=["timestamp"] + SENSORS)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if data.empty:
        raise ValueError("No valid sensor readings were found.")

    # Never combine recordings separated by gaps over 15 seconds.
    gaps = data["timestamp"].diff().dt.total_seconds()
    session_ids = (gaps.isna() | (gaps > 15)).cumsum()
    latest_session_id = session_ids.iloc[-1]
    data = data.loc[session_ids == latest_session_id].copy()

    # Average readings per minute.
    minute_data = (
        data.set_index("timestamp")[SENSORS]
        .resample("1min")
        .mean()
        .dropna()
    )

    if len(minute_data) < 3:
        raise ValueError(
            "At least 3 minutes of continuous sensor data are needed."
        )

    latest_time = minute_data.index[-1]
    latest = minute_data.iloc[-1]

    # Estimate temperature trend from the latest 10 minutes.
    recent = minute_data.tail(10)
    if len(recent) >= 3:
        temperature_slope = (
            recent["temperature"].iloc[-1]
            - recent["temperature"].iloc[0]
        ) / (len(recent) - 1)
    else:
        temperature_slope = 0.0

    # Limit the estimated trend to avoid extreme extrapolation.
    temperature_slope = float(np.clip(temperature_slope, -0.2, 0.2))

    rows = []

    for minutes_ahead in range(0, horizon_minutes + 1, 5):
        # Temperature trend fades over time.
        temperature_change = (
            temperature_slope
            * minutes_ahead
            * np.exp(-minutes_ahead / 20.0)
        )

        row = {
            "minutes_ahead": minutes_ahead,
            "temperature": float(
                latest["temperature"] + temperature_change
            ),
            # Persistence forecasts for the other raw sensor readings.
            "humidity": float(latest["humidity"]),
            "mq135": float(latest["mq135"]),
            "dust": float(latest["dust"]),
            "forecast_time": (
                latest_time + pd.Timedelta(minutes=minutes_ahead)
            ),
        }

        rows.append(row)

    forecast = pd.DataFrame(rows)

    return forecast, minute_data, latest_time
