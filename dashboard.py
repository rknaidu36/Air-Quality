from forecast_prototype import create_forecast
from datetime import datetime, timedelta
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import os
from rf_json_predictor import PurePythonRandomForest


def add_time_gap_breaks(data, gap_minutes=10):
    """Break chart lines across long gaps without changing source data."""
    if data.empty:
        return data.copy()

    plotted = data.sort_index().copy()
    plotted.index = pd.to_datetime(plotted.index, errors="coerce")
    plotted = plotted[~plotted.index.isna()]

    if len(plotted) < 2:
        return plotted

    rows = []
    previous_time = None

    for timestamp, row in plotted.iterrows():
        if previous_time is not None:
            gap = (timestamp - previous_time).total_seconds() / 60

            if gap > gap_minutes:
                midpoint = previous_time + (timestamp - previous_time) / 2
                rows.append((
                    midpoint,
                    {column: float("nan") for column in plotted.columns}
                ))

        rows.append((timestamp, row.to_dict()))
        previous_time = timestamp

    result = pd.DataFrame(
        [values for _, values in rows],
        index=pd.DatetimeIndex([time for time, _ in rows])
    )

    return result.sort_index()


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(
    BASE_DIR, "air_quality_data.csv"
)

MODEL_FILE = os.path.join(
    BASE_DIR, "random_forest_model.json"
)

alert_history_file = os.path.join(
    BASE_DIR, "alert_history.csv"
)

AQI_HISTORY_FILE = os.path.join(
    BASE_DIR, "aqi_history.csv"
)

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Air Quality Monitoring System",
    page_icon="🌍",
    layout="wide"
)

st_autorefresh(
    interval=5000,
    key="air_quality_refresh"
)

st.title("🌍 Air Quality Monitoring & Prediction System")
st.caption("IoT + Machine Learning Based Air Quality Monitoring")


# =========================================================
# LOAD DATA
# =========================================================


# =========================================================
# LOAD DATA - OPTIMIZED
# =========================================================

if not os.path.exists(DATA_FILE):
    st.error("air_quality_data.csv not found.")
    st.stop()

try:
    df = pd.read_csv(
        DATA_FILE,
        usecols=[
            "timestamp",
            "temperature",
            "humidity",
            "mq135",
            "dust"
        ],
        parse_dates=["timestamp"],
        dtype={
            "temperature": "float32",
            "humidity": "float32",
            "mq135": "float32",
            "dust": "float32"
        }
    )
except Exception as e:
    st.error(f"Unable to load sensor data: {e}")
    st.stop()

if df.empty:
    st.warning("No sensor data available.")
    st.stop()

df = df.dropna(
    subset=[
        "timestamp",
        "temperature",
        "humidity",
        "mq135",
        "dust"
    ]
)

df = df.sort_values(
    "timestamp",
    kind="stable"
).reset_index(drop=True)

if df.empty:
    st.warning("No valid sensor readings available.")
    st.stop()

# Latest sensor reading
latest = df.iloc[-1]
latest_time = latest["timestamp"]
current_time = pd.Timestamp.now()

# =========================================================
# SENSOR HEALTH MONITORING
# =========================================================

st.subheader("🔌 Sensor Health Monitoring")

if pd.notna(latest_time):
    time_difference = (
        current_time - latest_time
    ).total_seconds()

    if time_difference <= 15:
        st.success("🟢 Sensor data is updating normally")
    elif time_difference <= 60:
        st.warning("🟡 Sensor data update is delayed")
    else:
        st.error("🔴 Sensor data may be disconnected")

    st.write(f"Last sensor update: {latest_time}")

sensor_columns = [
    "temperature",
    "humidity",
    "mq135",
    "dust"
]

col1, col2, col3, col4 = st.columns(4)

for col, sensor in zip(
    [col1, col2, col3, col4],
    sensor_columns
):
    with col:
        value = latest[sensor]

        if pd.notna(value):
            st.success(f"🟢 {sensor.upper()}")
            st.metric(
                "Latest Reading",
                round(float(value), 2)
            )
        else:
            st.error(f"🔴 {sensor.upper()}")
            st.write("No valid reading")

# =========================================================
# LIVE SENSOR READINGS
# =========================================================

st.header("📡 Live Sensor Readings")

st.write(
    f"Last sensor reading: "
    f"**{latest_time.strftime('%Y-%m-%d %H:%M:%S')}**"
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "🌡 Temperature",
        f"{latest['temperature']:.2f} °C"
    )

with col2:
    st.metric(
        "💧 Humidity",
        f"{latest['humidity']:.2f} %"
    )

with col3:
    st.metric(
        "🧪 MQ-135",
        f"{latest['mq135']:.0f} ADC"
    )

with col4:
    st.metric(
        "🌫 Dust",
        f"{latest['dust']:.0f} ADC"
    )



# =========================================================
# DASHBOARD SUMMARY
# =========================================================

st.header("📊 Dashboard Summary")

summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

with summary_col1:
    st.metric("Total Sensor Readings", f"{len(df):,}")

with summary_col2:
    total_alerts = 0

    if os.path.exists(alert_history_file):
        alert_data = pd.read_csv(alert_history_file)
        total_alerts = len(alert_data)

    st.metric("Total Warning Events", total_alerts)

with summary_col3:
    highest_alert_prediction = "N/A"

    if os.path.exists(alert_history_file):
        summary_alerts = pd.read_csv(alert_history_file)

        if (
            not summary_alerts.empty
            and "Predicted Value" in summary_alerts.columns
        ):
            values = pd.to_numeric(
                summary_alerts["Predicted Value"],
                errors="coerce"
            ).dropna()

            if not values.empty:
                highest_alert_prediction = f"{values.max():.2f}"

    st.metric(
        "Highest Alert Prediction",
        highest_alert_prediction
    )

with summary_col4:
    st.metric(
        "Average Temperature",
        f"{df['temperature'].mean():.2f} °C"
    )

summary_col5, summary_col6 = st.columns(2)

with summary_col5:
    st.metric(
        "Average Humidity",
        f"{df['humidity'].mean():.2f} %"
    )

with summary_col6:
    st.metric(
        "Latest MQ-135 Reading",
        f"{latest['mq135']:.0f} ADC"
    )


# =========================================================
# DOWNLOAD PROJECT REPORTS
# =========================================================

st.header("📥 Download Project Reports")

download_col1, download_col2 = st.columns(2)

with download_col1:
    sensor_csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📊 Download Sensor Data CSV",
        data=sensor_csv,
        file_name="air_quality_sensor_report.csv",
        mime="text/csv"
    )

with download_col2:
    if os.path.exists(alert_history_file):
        alert_csv = pd.read_csv(
            alert_history_file
        ).to_csv(index=False).encode("utf-8")

        st.download_button(
            label="🚨 Download Alert History CSV",
            data=alert_csv,
            file_name="air_quality_alert_history.csv",
            mime="text/csv"
        )
    else:
        st.info("No alert history available yet.")

# =========================================================
# CURRENT AIR QUALITY
# =========================================================

st.header("🌍 Current Air Quality")

st.header("🤖 Air Quality ML Prediction")

st.caption(
    f"Prediction based on latest reading: "
    f"{latest['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}"
)

predicted_aqi = None
category = "Unavailable"
rf_model = None
feature_names = []

try:
    # Load trained Random Forest model
    if not os.path.exists(MODEL_FILE):
        st.error(f"Random Forest model not found: {MODEL_FILE}")
        st.stop()

    model_bundle = PurePythonRandomForest.from_json(MODEL_FILE)

    rf_model = model_bundle["model"]
    feature_names = model_bundle["features"]

    # =====================================================
    # RANDOM FOREST MODEL EVALUATION
    # =====================================================

    st.header("📊 Random Forest Model Evaluation")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("MAE", f"{model_bundle['mae']:.3f}")
    metric2.metric("RMSE", f"{model_bundle['rmse']:.3f}")
    metric3.metric("R² Score", f"{model_bundle['r2']:.3f}")

    metric4.metric(
        "Test Samples",
        model_bundle["testing_samples"]
    )

    st.caption(
        "Metrics are from the saved Random Forest model's chronological "
        "80/20 evaluation on the existing feature dataset. They measure "
        "agreement with that dataset's target labels, not certified AQI."
    )

    # =====================================================
    # FEATURE IMPORTANCE
    # =====================================================

    st.subheader("🌳 Random Forest Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": model_bundle["features"],
        "Importance": model_bundle["model"].feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=True
    )

    st.bar_chart(
        importance_df.set_index("Feature")["Importance"],
        horizontal=True
    )

    st.caption(
        "Feature importance shows how much each input feature contributes "
        "to the Random Forest model's predictions. It does not prove causation."
    )

    # =====================================================
    # BUILD CURRENT INPUT
    # =====================================================

    current_values = {
        "temperature": float(latest["temperature"]),
        "humidity": float(latest["humidity"]),
        "mq135": float(latest["mq135"]),
        "dust": float(latest["dust"]),

        "hour": int(latest["timestamp"].hour),
        "minute": int(latest["timestamp"].minute),

        "mq135_avg": float(df["mq135"].tail(5).mean()),
        "dust_avg": float(df["dust"].tail(5).mean()),

        "mq135_change": (
            float(df["mq135"].iloc[-1] - df["mq135"].iloc[-2])
            if len(df) >= 2 else 0.0
        ),

        "dust_change": (
            float(df["dust"].iloc[-1] - df["dust"].iloc[-2])
            if len(df) >= 2 else 0.0
        )
    }

    missing_features = [
        name for name in feature_names
        if name not in current_values
    ]

    if missing_features:
        raise ValueError(
            f"Unsupported model features: {missing_features}"
        )

    X_current = pd.DataFrame(
        [[current_values[name] for name in feature_names]],
        columns=feature_names
    )

    # =====================================================
    # RANDOM FOREST PREDICTION
    # =====================================================

    predicted_aqi = float(
        rf_model.predict(X_current)[0]
    )

    # =====================================================
    # CATEGORY CLASSIFICATION
    # =====================================================

    if predicted_aqi <= 50:
        category = "Good"

    elif predicted_aqi <= 100:
        category = "Satisfactory"

    elif predicted_aqi <= 200:
        category = "Moderate"

    elif predicted_aqi <= 300:
        category = "Poor"

    elif predicted_aqi <= 400:
        category = "Very Poor"

    else:
        category = "Severe"

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "🤖 Predicted AQI (dataset estimate)",
            f"{predicted_aqi:.2f}"
        )

    with col2:
        st.metric(
            "🌍 Indicative Category",
            category
        )

    if predicted_aqi <= 50:
        st.success("🟢 Indicative category: Good")

    elif predicted_aqi <= 100:
        st.info("🔵 Indicative category: Satisfactory")

    elif predicted_aqi <= 200:
        st.warning("🟡 Indicative category: Moderate")

    elif predicted_aqi <= 300:
        st.warning("🟠 Indicative category: Poor")

    elif predicted_aqi <= 400:
        st.error("🔴 Indicative category: Very Poor")

    else:
        st.error("🚨 Indicative category: Severe")

    st.write(
        "Prediction algorithm: **Random Forest Regression** | "
        f"Decision trees: **{model_bundle['n_estimators']}**"
    )

    st.caption(
        "The model predicts the existing dataset's derived air_quality_index "
        "target. Sensor readings have not been calibrated to reference "
        "pollutant concentrations; this is not an official AQI measurement."
    )

    # =====================================================
    # AIR QUALITY ALERT SYSTEM
    # =====================================================

    st.subheader("🚨 Air Quality Alerts")

    with st.expander("🧪 Test Alert System"):

        test_aqi = st.select_slider(
            "Select a test AQI value",
            options=[25, 75, 150, 250, 350, 450],
            value=75
        )

        st.write(f"Test prediction: **{test_aqi}**")

        if test_aqi <= 50:
            st.success("🟢 NORMAL: Air quality is good.")

        elif test_aqi <= 100:
            st.info("🔵 NOTICE: Continue monitoring.")

        elif test_aqi <= 200:
            st.warning("🟡 WARNING: Monitor air quality.")

        elif test_aqi <= 300:
            st.warning("🟠 ALERT: Reduce exposure.")

        elif test_aqi <= 400:
            st.error("🔴 CRITICAL: Very poor air quality.")

        else:
            st.error("🚨 SEVERE: Take precautions.")

    if predicted_aqi <= 50:
        st.success(
            "🟢 NORMAL: Air quality is currently satisfactory."
        )

    elif predicted_aqi <= 100:
        st.info(
            "🔵 NOTICE: Indicative air quality is satisfactory. "
            "Continue monitoring."
        )

    elif predicted_aqi <= 200:
        st.warning(
            "🟡 WARNING: Indicative air quality is moderate. "
            "Monitor conditions."
        )

    elif predicted_aqi <= 300:
        st.warning(
            "🟠 ALERT: Indicative air quality is poor. "
            "Consider reducing exposure."
        )

    elif predicted_aqi <= 400:
        st.error(
            "🔴 CRITICAL: Indicative air quality is very poor."
        )

    else:
        st.error(
            "🚨 SEVERE: Indicative air quality is severe. "
            "Take precautions."
        )

    # =====================================================
    # ALERT HISTORY
    # =====================================================

    st.subheader("📋 Alert History")

    if predicted_aqi > 100:

        event_time = latest["timestamp"].strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        alert_record = pd.DataFrame([{
            "Timestamp": event_time,
            "Predicted Value": round(predicted_aqi, 2),
            "Category": category,

            "Severity": (
                "Warning" if predicted_aqi <= 200
                else "Alert" if predicted_aqi <= 300
                else "Critical" if predicted_aqi <= 400
                else "Severe"
            )
        }])

        if os.path.exists(alert_history_file):

            old_history = pd.read_csv(alert_history_file)

            if event_time not in old_history["Timestamp"].astype(str).values:

                alert_record.to_csv(
                    alert_history_file,
                    mode="a",
                    header=False,
                    index=False
                )

        else:

            alert_record.to_csv(
                alert_history_file,
                index=False
            )

    if os.path.exists(alert_history_file):

        history_df = pd.read_csv(alert_history_file)

        st.dataframe(
            history_df.tail(20),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("📊 Alert Severity Summary")

        severity_counts = (
            history_df["Severity"]
            .value_counts()
            .rename_axis("Severity")
            .reset_index(name="Number of Events")
        )

        st.bar_chart(
            severity_counts.set_index("Severity")
        )

        st.caption(
            f"Total recorded warning events: {len(history_df)}"
        )

    else:
        st.info("No warning events recorded yet.")

except Exception as e:

    predicted_aqi = None
    category = "Unavailable"

    st.error(
        f"Random Forest prediction could not be generated: {e}"
    )
# =========================================================
# RECENT DATA
# =========================================================

st.header("📊 Recent Sensor Data")

st.dataframe(
    df.tail(10).iloc[::-1],
    use_container_width=True
)


# =========================================================
# SENSOR AND AQI TRENDS - OPTIMIZED
# =========================================================

st.header("📈 Sensor & AQI Trends")

sensor_columns = [
    "temperature",
    "humidity",
    "mq135",
    "dust"
]

# Keep the original readings unchanged
raw_chart_data = df.set_index("timestamp")[sensor_columns].copy()

# Use one-minute averages for sensor chart display
# Original CSV data is not modified or deleted
chart_display_data = (
    raw_chart_data
    .resample("1min")
    .mean()
    .dropna(how="all")
)

# Add visual breaks across recording gaps
chart_data = add_time_gap_breaks(
    chart_display_data,
    gap_minutes=10
)

st.caption(
    "Sensor charts display one-minute averages calculated from "
    "all available readings. Original readings are preserved. "
    "A line break indicates a recording gap longer than 10 minutes."
)


# =========================================================
# TEMPERATURE TREND
# =========================================================

st.subheader("🌡️ Temperature Trend")

st.line_chart(chart_data["temperature"])


# =========================================================
# HUMIDITY TREND
# =========================================================

st.subheader("💧 Humidity Trend")

st.line_chart(chart_data["humidity"])


# =========================================================
# MQ-135 TREND
# =========================================================

st.subheader("🧪 MQ-135 Trend")

st.line_chart(chart_data["mq135"])


# =========================================================
# DUST SENSOR TREND
# =========================================================

st.subheader("🌫️ Dust Sensor Trend")

st.line_chart(chart_data["dust"])


# =========================================================
# LIVE AQI PREDICTION TREND
# =========================================================

st.subheader("🤖 AQI Prediction Trend")

try:

    # Calculate model features using ALL original readings
    history_features = pd.DataFrame(
        index=raw_chart_data.index
    )

    history_features["temperature"] = raw_chart_data["temperature"]
    history_features["humidity"] = raw_chart_data["humidity"]
    history_features["mq135"] = raw_chart_data["mq135"]
    history_features["dust"] = raw_chart_data["dust"]

    history_features["hour"] = raw_chart_data.index.hour
    history_features["minute"] = raw_chart_data.index.minute

    history_features["mq135_avg"] = (
        raw_chart_data["mq135"]
        .rolling(window=5, min_periods=1)
        .mean()
    )

    history_features["dust_avg"] = (
        raw_chart_data["dust"]
        .rolling(window=5, min_periods=1)
        .mean()
    )

    history_features["mq135_change"] = (
        raw_chart_data["mq135"].diff().fillna(0)
    )

    history_features["dust_change"] = (
        raw_chart_data["dust"].diff().fillna(0)
    )

    # Sample model features once per minute AFTER feature calculation
    # This preserves the original five-reading rolling calculations
    sampled_features = (
        history_features
        .resample("1min")
        .last()
        .dropna()
    )

    X_history = sampled_features[feature_names]

    # Predict only the sampled historical points
    aqi_history = rf_model.predict(X_history)

    aqi_chart = pd.DataFrame(
        {"Predicted AQI": aqi_history},
        index=sampled_features.index
    )

    aqi_chart = add_time_gap_breaks(
        aqi_chart,
        gap_minutes=10
    )

    st.line_chart(aqi_chart)

except Exception as e:

    aqi_history = []

    st.warning(
        f"Random Forest AQI trend could not be generated: {e}"
    )


# =========================================================

# =========================================================
# AQI HISTORY
# =========================================================

st.header("📊 AQI History")

# Create history file if it does not exist
if not os.path.exists(AQI_HISTORY_FILE):

    history_df = pd.DataFrame(
        columns=["timestamp", "aqi"]
    )

    history_df.to_csv(
        AQI_HISTORY_FILE,
        index=False
    )


# Read existing AQI history
history_df = pd.read_csv(
    AQI_HISTORY_FILE
)


# Save current prediction only if successful
if predicted_aqi is not None:

    new_prediction = pd.DataFrame([{
        "timestamp": latest["timestamp"],
        "aqi": predicted_aqi
    }])

    history_df = pd.concat(
        [history_df, new_prediction],
        ignore_index=True
    )

    history_df = history_df.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    history_df = history_df.tail(100)

    history_df.to_csv(
        AQI_HISTORY_FILE,
        index=False
    )


# =========================================================
# DISPLAY AQI HISTORY
# =========================================================

history_df["timestamp"] = pd.to_datetime(
    history_df["timestamp"],
    errors="coerce"
)

history_df["aqi"] = pd.to_numeric(
    history_df["aqi"],
    errors="coerce"
)

history_df = history_df.dropna()

if not history_df.empty:

    chart_df = history_df.set_index(
        "timestamp"
    )[["aqi"]]

    chart_df = add_time_gap_breaks(
        chart_df,
        gap_minutes=10
    )

    st.line_chart(
        chart_df["aqi"]
    )

    st.caption(
        f"Showing the latest {len(history_df)} AQI predictions."
    )

else:

    st.info("No AQI history available yet.")


# =========================================================
# DOWNLOAD AQI HISTORY
# =========================================================

st.header("📥 Download AQI History")

if os.path.exists(AQI_HISTORY_FILE):

    aqi_history_df = pd.read_csv(
        AQI_HISTORY_FILE
    )

    csv_data = aqi_history_df.to_csv(
        index=False
    )

    st.download_button(
        label="📥 Download AQI History",
        data=csv_data,
        file_name="aqi_history.csv",
        mime="text/csv",
        key="download_aqi_history"
    )

else:

    st.info("No AQI history available yet.")
# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Air Quality Monitoring and Prediction System | "
    "ESP32 + IoT + Machine Learning"
)


# =========================================================
# EXPERIMENTAL 2-HOUR SENSOR FORECAST
# =========================================================


st.divider()

st.header(
    "Experimental 2-Hour Air Quality Forecast"
)

st.warning(
    "UNVALIDATED FORECAST: This prototype extrapolates recent sensor "
    "trends. It has not been validated against future measurements. "
    "Sensor outputs are not official AQI values."
)


# Keep forecast visible across Streamlit reruns
if "forecast_result" not in st.session_state:
    st.session_state["forecast_result"] = None

if "forecast_error" not in st.session_state:
    st.session_state["forecast_error"] = None


# =========================================================
# REFRESH FORECAST
# =========================================================

if st.button(
    "Refresh 2-Hour Forecast",
    key="refresh_2hr_forecast"
):

    try:

        st.session_state["forecast_result"] = create_forecast(120)

        st.session_state["forecast_error"] = None

    except Exception as exc:

        st.session_state["forecast_result"] = None

        st.session_state["forecast_error"] = str(exc)


if st.session_state["forecast_error"]:

    st.error(
        f"Unable to generate forecast: "
        f"{st.session_state['forecast_error']}"
    )


result = st.session_state["forecast_result"]


# =========================================================
# DISPLAY FORECAST
# =========================================================

if result is None:

    st.info(
        "Click **Refresh 2-Hour Forecast** "
        "to generate the experimental forecast."
    )

else:

    forecast, forecast_history, latest_time = result

    st.caption(
        f"Forecast based on readings through "
        f"{latest_time.strftime('%Y-%m-%d %H:%M:%S')}. "
        "The forecast does not automatically update until you click Refresh."
    )

    latest_forecast_reading = forecast_history.iloc[-1]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Temperature",
        f"{latest_forecast_reading['temperature']:.2f} °C"
    )

    c2.metric(
        "Humidity",
        f"{latest_forecast_reading['humidity']:.2f} %"
    )

    c3.metric(
        "MQ-135 Output",
        f"{latest_forecast_reading['mq135']:.0f} ADC"
    )

    c4.metric(
        "Dust Sensor Output",
        f"{latest_forecast_reading['dust']:.0f} ADC"
    )

    # =====================================================
    # RECENT MEASUREMENTS AND FORECAST
    # =====================================================

    st.subheader(
        "Recent Measurements and Experimental Forecast"
    )

    st.caption(
        "Recent measurements and future estimates are shown separately; "
        "scales differ by sensor."
    )

    sensor_specs = [
        ("temperature", "Temperature", "°C"),
        ("humidity", "Humidity", "%"),
        ("mq135", "MQ-135 Sensor Output", "ADC"),
        ("dust", "Dust Sensor Output", "ADC")
    ]

    for sensor, title, unit in sensor_specs:

        st.markdown(
            f"**{title} ({unit})**"
        )

        recent = forecast_history.tail(10)[
            [sensor]
        ].copy()

        recent.index = list(
            range(-len(recent) + 1, 1)
        )

        recent.index.name = (
            "Minutes relative to forecast start"
        )

        st.caption(
            "Recent measured values (minute averages)"
        )

        st.line_chart(
            recent,
            height=180
        )

        projected = forecast.set_index(
            "minutes_ahead"
        )[[sensor]].copy()

        projected.index.name = "Minutes ahead"

        st.caption(
            "Experimental forecast — unvalidated"
        )

        st.line_chart(
            projected,
            height=180
        )

    # =====================================================
    # FORECAST CHECKPOINTS
    # =====================================================

    st.subheader(
        "Forecast at 30-Minute Intervals"
    )

    checkpoints = forecast[
        forecast["minutes_ahead"] % 30 == 0
    ][
        [
            "forecast_time",
            "minutes_ahead",
            "temperature",
            "humidity",
            "mq135",
            "dust"
        ]
    ].copy()

    checkpoints.columns = [
        "Forecast Time",
        "Minutes Ahead",
        "Temperature (°C)",
        "Humidity (%)",
        "MQ-135 Output (ADC)",
        "Dust Sensor Output (ADC)"
    ]

    st.dataframe(
        checkpoints.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "This is a heuristic trend estimate, not a trained or validated "
        "two-hour prediction. Compare it with readings collected later "
        "before relying on its accuracy."
    )
