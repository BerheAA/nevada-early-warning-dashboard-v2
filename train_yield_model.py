
"""Train a yield prediction model for the Nevada Early Warning Dashboard.

- Reads:  data/yield_training_data.csv
- Trains: RandomForestRegressor (or similar)
- Saves:  data/yield_model.pkl

The dashboard expects the model to take features in this order:
[seasonal_rain, avg_sm, et_fraction, crop_encoded]
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# -----------------------------
# CONFIG
# -----------------------------

DATA_PATH = os.path.join("data", "yield_training_data.csv")
MODEL_PATH = os.path.join("data", "yield_model.pkl")

# Must match the mapping used in app.py
CROP_MAP = {
    "Alfalfa": 0,
    "Pasture": 1,
    "Small grains": 2,
    "Corn silage": 3,
    "Vegetables": 4,
    "Other": 5,
}

# Column names expected in the training CSV
COL_CROP = "crop"
COL_YIELD = "yield_t_ha"
COL_RAIN = "seasonal_rain_mm"          # total rainfall (mm)
COL_SM = "avg_sm_pctFC"                # average soil moisture (% FC) over season
COL_ET = "seasonal_et_mm"              # ET demand (mm)
COL_IRR = "seasonal_irrigation_mm"     # irrigation applied (mm) – optional but recommended


# -----------------------------
# LOAD AND PREPARE DATA
# -----------------------------

def load_and_prepare_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Training data not found at {DATA_PATH}. "
            "Create data/yield_training_data.csv with field-level summaries."
        )

    df = pd.read_csv(DATA_PATH)

    # Basic checks
    required_cols = [COL_CROP, COL_YIELD, COL_RAIN, COL_SM, COL_ET]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Training data is missing required columns: {missing}")

    if COL_IRR not in df.columns:
        # If you don't have irrigation column, assume 0 (rainfed or ET fraction from rain only)
        df[COL_IRR] = 0.0

    # Drop rows with missing target
    df = df.dropna(subset=[COL_YIELD])

    # Create ET fraction: (rain + irrigation) / ET
    df["et_fraction"] = (df[COL_RAIN] + df[COL_IRR]) / (df[COL_ET] + 1e-6)

    # Clip ET fraction into a sensible range (e.g., 0–1.5)
    df["et_fraction"] = df["et_fraction"].clip(lower=0.0, upper=1.5)

    # Rename to match feature names used in the dashboard
    df["seasonal_rain"] = df[COL_RAIN]
    df["avg_sm"] = df[COL_SM]

    # Encode crop using CROP_MAP, unknowns mapped to "Other"
    df["crop_encoded"] = df[COL_CROP].map(lambda x: CROP_MAP.get(x, CROP_MAP["Other"]))

    # Features and target
    feature_cols = ["seasonal_rain", "avg_sm", "et_fraction", "crop_encoded"]
    X = df[feature_cols].values
    y = df[COL_YIELD].values

    return df, X, y


# -----------------------------
# TRAIN MODEL
# -----------------------------

def train_model(X, y, random_state=42):
    """Train a RandomForestRegressor."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)

    print("Model performance on hold-out test set:")
    print(f"  R²   = {r2:0.3f}")
    print(f"  RMSE = {rmse:0.3f} t/ha")

    return model


# -----------------------------
# SAVE MODEL
# -----------------------------

def save_model(model, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved trained model to: {path}")


# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":
    print("Loading and preparing training data...")
    df, X, y = load_and_prepare_data()
    print(f"Training samples: {len(df)}")

    print("Training model...")
    model = train_model(X, y)

    print("Saving model...")
    save_model(model)

    print("Done. You can now run the Streamlit dashboard and it will use the ML model if found.")
