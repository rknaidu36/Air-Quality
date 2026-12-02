
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("========== RANDOM FOREST TRAINING ==========")

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "ml_features.csv"
MODEL_FILE = BASE_DIR / "random_forest_model.pkl"

# Load dataset
df = pd.read_csv(DATA_FILE)

features = [
    "temperature",
    "humidity",
    "mq135",
    "dust",
    "hour",
    "minute",
    "mq135_avg",
    "dust_avg",
    "mq135_change",
    "dust_change"
]

target = "air_quality_index"

# Validate dataset
required_columns = features + [target]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[required_columns].apply(pd.to_numeric, errors="coerce")
df = df.dropna().reset_index(drop=True)

if len(df) < 10:
    raise ValueError("Not enough valid records for model training.")

X = df[features]
y = df[target]

# Chronological 80/20 split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred) if len(y_test) >= 2 else float("nan")

print("\n========== DATASET DETAILS ==========")
print("Total records     :", len(df))
print("Training records  :", len(X_train))
print("Testing records   :", len(X_test))
print("Input features    :", len(features))

print("\n========== MODEL DETAILS ==========")
print("Algorithm         : Random Forest Regression")
print("Decision trees    : 100")
print("Random state      : 42")

print("\n========== EVALUATION RESULTS ==========")
print("MAE  :", round(mae, 3))
print("RMSE :", round(rmse, 3))
print("R2   :", round(r2, 3))

# Display feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))

# Save model and metadata separately from KNN
model_bundle = {
    "model": model,
    "features": features,
    "algorithm": "RandomForestRegressor",
    "n_estimators": 100,
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "mae": float(mae),
    "rmse": float(rmse),
    "r2": float(r2)
}

joblib.dump(model_bundle, MODEL_FILE)

print("\nRandom Forest model saved successfully:")
print(MODEL_FILE)
