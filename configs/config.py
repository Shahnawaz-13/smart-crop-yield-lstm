from pathlib import Path

# Project Root & Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "dataset" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
REPORTS_DIR = BASE_DIR / "reports"

for _dir in (DATA_RAW_DIR, DATA_PROCESSED_DIR, SAVED_MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Feature Schema
CATEGORICAL_COLS = ["State", "District", "Crop", "Season"]

SOIL_AND_AGRI_COLS = [
    "Area",
    "Nitrogen",
    "Phosphorus",
    "Potassium",
    "Soil_Moisture",
    "Soil_pH",
]

WEATHER_SEQ_COLS = [
    "Temperature",       # Mean daily temp (°C)
    "Rainfall",          # Precipitation (mm)
    "Humidity",          # Relative humidity (%)
    "Wind_Speed",        # Wind speed at 2m (m/s)
    "Pressure",          # Surface pressure (kPa)
    "Solar_Radiation",   # All-sky insolation (MJ/m²/day)
    "Sunshine_Hours",    # Derived daylight/sunshine proxy (hrs)
]

TARGET_COL = "Yield"     # Tonnes per hectare (NEVER include Production as input)

# Chronological Split Boundaries (Adjust to match your dataset years)
TRAIN_END_YEAR = 2013
VAL_END_YEAR = 2016
# Test set: > VAL_END_YEAR

# Sequence & Model Hyperparameters
SEQUENCE_LENGTH = 6      # 6 monthly steps per growing season (Kharif/Rabi)
BASE_TEMP_GDD = 10.0     # Base temperature (°C) for Growing Degree Days

LSTM_CONFIG = {
    "lstm_units_1": 64,
    "lstm_units_2": 32,
    "dense_units": 32,
    "dropout_rate": 0.2,
    "learning_rate": 1e-3,
    "batch_size": 32,
    "epochs": 100,
    "patience": 12,
}

# Sample District Centroids for NASA POWER Weather API (Expand as needed)
DISTRICT_COORDS = {
    "Purba Medinipur": (22.0667, 88.0698),
    "Bardhaman": (23.2324, 87.8615),
    "Ludhiana": (30.9010, 75.8573),
    "Karnal": (29.6857, 76.9905),
    "Nashik": (19.9975, 73.7898),
}

# Growing Season Month Windows (1-indexed months)
SEASON_MONTHS = {
    "Kharif": [6, 7, 8, 9, 10, 11],
    "Rabi": [11, 12, 1, 2, 3, 4],
    "Summer": [2, 3, 4, 5, 6, 7],
}

# Artifact File Paths
PREPROCESSOR_PATH = SAVED_MODELS_DIR / "preprocessor.joblib"
BEST_BASELINE_PATH = SAVED_MODELS_DIR / "xgboost_model.joblib"
LSTM_MODEL_PATH = SAVED_MODELS_DIR / "multi_input_lstm.keras"
METRICS_PATH = SAVED_MODELS_DIR / "metrics.json"
SQLITE_DB_URL = f"sqlite:///{BASE_DIR / 'database' / 'predictions.db'}"