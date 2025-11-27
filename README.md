# Nevada Drought & Frost Early Warning and Yield Forecasting Dashboard (v4)

This package contains:

- A Streamlit dashboard for Nevada early warning:
  - SPI-30 / SPI-90 meteorological drought
  - Root-zone soil moisture (% of field capacity) using SSURGO-like FC/PWP
  - 10-day frost risk
  - Irrigation stress indicator (ET deficit + soil moisture)
  - GDD, heat stress days, freeze events
  - County-level overview of SPI & soil moisture
  - Yield forecasting with:
    - Rule-based model
    - ML model hook (RandomForest) via `data/yield_model.pkl`

- A **training script** to build a real ML yield model:
  - `train_yield_model.py`
  - Uses `data/yield_training_data.csv`
  - Saves `data/yield_model.pkl`

## Folder structure

```text
nevada_early_warning_dashboard_v4_full_real/
│
├── app.py
├── train_yield_model.py
├── requirements.txt
├── README.md
└── data/
    ├── climate_fallback.csv
    ├── soil_moisture_fallback.csv
    ├── forecast_fallback.csv
    ├── ssurgo_nevada.csv
    ├── openet_et.csv
    ├── freeze_climatology.csv
    ├── yield_training_data.csv
    └── yield_model.pkl   # placeholder – overwritten by training script
```

## How to run the dashboard

1. (Optional) Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the dashboard:

```bash
streamlit run app.py
```

## How to train the ML yield model

1. Inspect or replace `data/yield_training_data.csv` with your real field- or county-level data.
   Required columns:

   - `crop`                  (e.g., Alfalfa, Pasture, Small grains, Corn silage, Vegetables, Other)
   - `yield_t_ha`            (observed yield in t/ha)
   - `seasonal_rain_mm`      (total rainfall over the season, mm)
   - `avg_sm_pctFC`          (average soil moisture (% of FC) over the season)
   - `seasonal_et_mm`        (total ET demand, mm)
   - `seasonal_irrigation_mm` (optional but recommended, irrigation applied, mm)

2. From the project folder, run:

```bash
python train_yield_model.py
```

This will:

- Read `data/yield_training_data.csv`
- Train a `RandomForestRegressor`
- Evaluate it on a hold-out test set (prints R² and RMSE)
- Save the model to `data/yield_model.pkl`

3. Restart the Streamlit app (if needed). The dashboard will now use the trained ML model
instead of the placeholder, via the `ml_yield_model(...)` function in `app.py`.
