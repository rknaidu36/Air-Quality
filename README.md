# Air Quality Monitoring Dashboard

A Flask-based air-quality monitoring dashboard for validating uploaded sensor datasets, calculating key pollution statistics, identifying risk levels, and forecasting short-term trends from environmental data.

## Overview

This project processes CSV-based air-quality sensor data and presents actionable insights through a browser dashboard. It allows users to:

- Upload CSV datasets
- Validate required fields and data quality
- Analyze pollutant statistics for PM2.5, PM10, CO, NO2, O3, temperature, and humidity
- Assess air-quality risk conditions
- Explore trend patterns over time
- View a short predictive forecast for selected metrics
- Receive live readings from a sensor gateway over HTTP

## Features

- CSV upload and validation
- Dataset integrity checks for missing or invalid values
- Summary statistics for multiple air-quality metrics
- Risk evaluation for pollution exposure
- Trend analysis and visualization support
- Predictive model for simple forecasting
- Clean web dashboard interface

## Tech Stack

- Python
- Flask
- Pandas
- HTML/CSS/JavaScript

## Project Structure

```text
Air_quality-project/
├── app.py
├── requirements.txt
├── README.md
├── air_quality_sample.csv
├── services/
│   ├── analytics.py
│   ├── data_loader.py
│   ├── predictor.py
│   ├── risk_engine.py
│   ├── trends.py
│   ├── validator.py
│   └── __init__.py
├── static/
│   ├── css/
│   └── js/
├── templates/
│   └── dashboard.html
├── uploads/
└── .gitignore
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/rknaidu36/Air-Quality.git
cd Air-Quality
```

2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate the environment:

- Windows:

```bash
venv\Scripts\activate
```

- macOS/Linux:

```bash
source venv/bin/activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run the app:

```bash
python app.py
```

Then open the app in your browser at:

```text
http://127.0.0.1:5000
```

## Deployment

This app is ready for hosting on platforms such as Render or Railway.

### Render deployment

1. Push the project to GitHub.
2. Create a new Web Service on Render.
3. Connect the repository.
4. Set the build command:

```bash
pip install -r requirements.txt
```

5. Set the start command:

```bash
gunicorn app:app
```

6. Deploy the service.

## Sample Data

The repository includes `air_quality_sample.csv` as a sample dataset for testing and demonstration.

## Live Sensor Integration

The dashboard accepts one reading or a batch at `POST /api/sensor-readings`.
Required fields are `station_id`, `timestamp`, `pm2_5`, `pm10`, `co`, `no2`,
and `o3`; `temperature` and `humidity` are optional. Readings are persisted in
SQLite and the dashboard polls `GET /api/live` every 30 seconds.

Example request:

```bash
curl -X POST http://127.0.0.1:5000/api/sensor-readings \
	-H "Content-Type: application/json" \
	-d '{"station_id":"ST-01","timestamp":"2026-09-10T10:00:00Z","pm2_5":18.4,"pm10":31.2,"co":0.3,"no2":14,"o3":62,"temperature":24.1,"humidity":58}'
```

The forecast uses the latest stored readings and produces six hourly estimates
with the existing transparent linear-trend model. A production deployment
should place the API behind authentication and HTTPS before connecting devices.

### USB/Serial Sensor

For an Arduino, Raspberry Pi, or other USB serial sensor, install the updated
requirements and make the device print one JSON object per line. Start the
dashboard first, then run the bridge using the COM port shown by Windows:

```powershell
py -m pip install -r requirements.txt
py sensor_bridge.py --port COM3 --baud 9600
```

Replace `COM3` and `9600` with the port and baud rate used by your sensor. The
bridge forwards each line to the Flask API, where it is validated, stored, and
used for the six-hour forecast. Wi-Fi sensors can call the API directly and do
not need the bridge.

## License

This project is for educational and portfolio use.

## Submission Summary

This project presents a practical environmental analytics dashboard that turns raw air-quality sensor CSV data into a structured monitoring interface. It validates data quality, calculates pollution metrics, highlights exposure risk, and provides a predictive overview for decision support. The system is designed to be easy to run locally and straightforward to host online for real-world use.
