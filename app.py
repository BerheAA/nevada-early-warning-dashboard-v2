import streamlit as st
import pandas as pd
import numpy as np
import requests
import pydeck as pdk
from datetime import date, timedelta, datetime

# Optional ML model loading
try:
    import joblib
except ImportError:
    joblib = None

# -------------------------
# CONFIG
# -------------------------

st.set_page_config(
    page_title="Nevada Drought & Frost Early Warning and Yield Forecasting Dashboard",
    layout="wide"
)

# Light theme / softer background
st.markdown(
    """
    <style>
    html, body, [data-testid="stApp"] {
        background-color: #f5f5f5;
    }
    [data-testid="stSidebar"] {
        background-color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/era5"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# If you later use the real OpenET API, put your key here and update get_openet_et()
OPENET_API_KEY = None  # "YOUR_OPENET_API_KEY_HERE"

# Approximate centroids for Nevada counties (for map + quick selection)
NEVADA_COUNTIES = {
    "Carson City": {"lat": 39.1638, "lon": -119.7674},
    "Churchill": {"lat": 39.5687, "lon": -118.4868},
    "Clark": {"lat": 36.2149, "lon": -115.0130},
    "Douglas": {"lat": 38.9050, "lon": -119.6151},
    "Elko": {"lat": 41.1500, "lon": -115.3590},
    "Esmeralda": {"lat": 37.7884, "lon": -117.6320},
    "Eureka": {"lat": 39.5120, "lon": -116.2540},
    "Humboldt": {"lat": 41.4021, "lon": -118.1108},
    "Lander": {"lat": 39.8752, "lon": -116.9852},
    "Lincoln": {"lat": 37.6172, "lon": -114.9009},
    "Lyon": {"lat": 39.0473, "lon": -119.1870},
    "Mineral": {"lat": 38.6314, "lon": -118.4760},
    "Nye": {"lat": 38.0556, "lon": -116.4016},
    "Pershing": {"lat": 40.4445, "lon": -118.4868},
    "Storey": {"lat": 39.4138, "lon": -119.3969},
    "Washoe": {"lat": 40.6153, "lon": -119.6627},
    "White Pine": {"lat": 39.4718, "lon": -114.9024},
}

# Default soil properties if SSURGO lookup fails
DEFAULT_SOIL = {
    "texture": "loam",
    "FC": 0.30,   # vol/vol
    "PWP": 0.10,  # vol/vol
    "root_depth_mm": 800,
}

BASE_TEMP_GDD = 10.0  # °C, configurable in UI later if needed

# -------------------------
# UTILITIES
# -------------------------

def _safe_request(url: str, params: dict, timeout: int = 20):
    """Wrapper around requests.get with basic error handling."""
    try:
        r = requests.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.warning(f"Online data request failed: {e}. Using fallback data if available.")
        return None

def _ensure_date(d):
    if isinstance(d, datetime):
        return d.date()
    return d

# -------------------------
# SOIL (SSURGO-LIKE) LOOKUP
# -------------------------

@st.cache_data(show_spinner=False)
def get_soil_from_ssurgo_like(lat, lon):
    """
    Prototype SSURGO lookup.
    Tries to read from data/ssurgo_nevada.csv with columns:
      county, lat, lon, texture, FC, PWP, root_depth_mm
    and finds nearest point. If not found, return DEFAULT_SOIL.
    """
    try:
        df = pd.read_csv("data/ssurgo_nevada.csv")
        # crude nearest by county centroid / lat-lon distance
        df["dist2"] = (df["lat"] - lat) ** 2 + (df["lon"] - lon) ** 2
        row = df.loc[df["dist2"].idxmin()]
        return {
            "texture": row.get("texture", DEFAULT_SOIL["texture"]),
            "FC": float(row.get("FC", DEFAULT_SOIL["FC"])),
            "PWP": float(row.get("PWP", DEFAULT_SOIL["PWP"])),
            "root_depth_mm": float(row.get("root_depth_mm", DEFAULT_SOIL["root_depth_mm"])),
        }
    except Exception:
        return DEFAULT_SOIL.copy()

# -------------------------
# DATA ACCESS FUNCTIONS
# -------------------------

@st.cache_data(show_spinner=False)
def get_historical_climate_nevada(lat, lon, start_date, end_date):
    """
    Daily precip & temperature from Open-Meteo ERA5.
    Fallback: data/climate_fallback.csv (date,prcp,tmax,tmin).
    """
    start_date = _ensure_date(start_date)
    end_date = _ensure_date(end_date)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min",
        "timezone": "America/Los_Angeles",
    }

    data = _safe_request(OPEN_METEO_ARCHIVE_URL, params)

    if data is not None and "daily" in data:
        d = data["daily"]
        df = pd.DataFrame({
            "date": pd.to_datetime(d["time"]),
            "prcp": d["precipitation_sum"],
            "tmax": d["temperature_2m_max"],
            "tmin": d["temperature_2m_min"],
        })
        return df.set_index("date")

    # Fallback to local CSV
    try:
        df = pd.read_csv("data/climate_fallback.csv", parse_dates=["date"])
        df = df.set_index("date")
        return df.loc[(df.index >= pd.to_datetime(start_date)) &
                      (df.index <= pd.to_datetime(end_date))]
    except Exception as e:
        st.error(f"No climate fallback data found or failed to read: {e}")
        dates = pd.date_range(start_date, end_date)
        df = pd.DataFrame({
            "date": dates,
            "prcp": np.zeros(len(dates)),
            "tmax": np.full(len(dates), 25.0),
            "tmin": np.full(len(dates), 10.0),
        }).set_index("date")
        return df

@st.cache_data(show_spinner=False)
def get_soil_moisture_nevada(lat, lon, start_date, end_date, FC=None, PWP=None):
    """
    Daily volumetric soil moisture (0-7, 7-28, 28-100 cm) from ERA5-Land.
    Converted to root-zone SM and % of FC, using soil FC/PWP from SSURGO-like lookup.
    Fallback: data/soil_moisture_fallback.csv (date,sm_rootzone,sm_pct_FC).
    """
    start_date = _ensure_date(start_date)
    end_date = _ensure_date(end_date)

    # Soil properties
    soil_par = get_soil_from_ssurgo_like(lat, lon)
    FC_use = FC if FC is not None else soil_par["FC"]
    PWP_use = PWP if PWP is not None else soil_par["PWP"]

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "soil_moisture_0_7cm,soil_moisture_7_28cm,soil_moisture_28_100cm",
        "timezone": "America/Los_Angeles",
    }

    data = _safe_request(OPEN_METEO_ARCHIVE_URL, params)

    if data is not None and "daily" in data:
        d = data["daily"]
        df = pd.DataFrame({
            "date": pd.to_datetime(d["time"]),
            "sm_0_7": d["soil_moisture_0_7cm"],
            "sm_7_28": d["soil_moisture_7_28cm"],
            "sm_28_100": d["soil_moisture_28_100cm"],
        })

        df["sm_rootzone"] = (df["sm_0_7"] + df["sm_7_28"] + df["sm_28_100"]) / 3.0

        df["sm_pct_FC"] = ((df["sm_rootzone"] - PWP_use) / (FC_use - PWP_use)) * 100
        df["sm_pct_FC"] = df["sm_pct_FC"].clip(lower=0, upper=120)

        return df.set_index("date")

    # Fallback
    try:
        df = pd.read_csv("data/soil_moisture_fallback.csv", parse_dates=["date"])
        df = df.set_index("date")
        return df.loc[(df.index >= pd.to_datetime(start_date)) &
                      (df.index <= pd.to_datetime(end_date))]
    except Exception as e:
        st.error(f"No soil moisture fallback data found or failed to read: {e}")
        dates = pd.date_range(start_date, end_date)
        sm = 50 + 10 * np.sin(np.linspace(0, 4 * np.pi, len(dates)))
        df = pd.DataFrame({
            "date": dates,
            "sm_rootzone": sm,
            "sm_pct_FC": sm
        }).set_index("date")
        return df

@st.cache_data(show_spinner=False)
def get_forecast_nevada(lat, lon, days_ahead=10):
    """
    10-day Tmin forecast from Open-Meteo.
    Fallback: data/forecast_fallback.csv (date,tmin_fc).
    """
    today = date.today()
    end = today + timedelta(days=days_ahead)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": today.isoformat(),
        "end_date": end.isoformat(),
        "daily": "temperature_2m_min",
        "timezone": "America/Los_Angeles",
    }

    data = _safe_request(OPEN_METEO_FORECAST_URL, params)

    if data is not None and "daily" in data:
        d = data["daily"]
        df = pd.DataFrame({
            "date": pd.to_datetime(d["time"]),
            "tmin_fc": d["temperature_2m_min"],
        })
        return df.set_index("date")

    # Fallback
    try:
        df = pd.read_csv("data/forecast_fallback.csv", parse_dates=["date"])
        df = df.set_index("date")
        return df.loc[(df.index >= pd.to_datetime(today)) &
                      (df.index <= pd.to_datetime(end))]
    except Exception as e:
        st.error(f"No forecast fallback data found or failed to read: {e}")
        dates = pd.date_range(today, end)
        tmin = np.random.normal(2, 5, len(dates))
        df = pd.DataFrame({"date": dates, "tmin_fc": tmin}).set_index("date")
        return df

@st.cache_data(show_spinner=False)
def get_openet_et_like(lat, lon, start_date, end_date):
    """
    Prototype OpenET integration.

    Tries to read from data/openet_et.csv with columns:
      lat, lon, date, et_mm

    If not found, falls back to a sinusoidal ET pattern.
    You can later replace this with a real OpenET API call.
    """
    start_date = _ensure_date(start_date)
    end_date = _ensure_date(end_date)

    try:
        df = pd.read_csv("data/openet_et.csv", parse_dates=["date"])
        # crude filter by nearest point
        df["dist2"] = (df["lat"] - lat) ** 2 + (df["lon"] - lon) ** 2
        nearest = df["dist2"].min()
        df_near = df.loc[df["dist2"] == nearest].copy()
        df_near = df_near[(df_near["date"] >= pd.to_datetime(start_date)) &
                          (df_near["date"] <= pd.to_datetime(end_date))]
        if len(df_near) > 0:
            return df_near.set_index("date")[["et_mm"]]
    except Exception:
        pass

    # Fallback placeholder
    dates = pd.date_range(start_date, end_date)
    n = len(dates)
    et = 4 + 3 * np.sin(np.linspace(-np.pi / 2, np.pi / 2, n))
    df = pd.DataFrame({"date": dates, "et_mm": et}).set_index("date")
    return df

def get_et_nevada(lat, lon, start_date, end_date):
    """
    Wrapper for ET; currently uses OpenET-like CSV or synthetic ET.
    """
    return get_openet_et_like(lat, lon, start_date, end_date)

# -------------------------
# ANALYTICAL FUNCTIONS
# -------------------------

def compute_spi_simple(precip_series, scale_days=30):
    """Simplified SPI-like standardized rolling anomaly."""
    roll = precip_series.rolling(scale_days, min_periods=int(scale_days / 2)).sum()
    spi = (roll - roll.mean()) / (roll.std() + 1e-6)
    return spi

def classify_spi(spi_value: float) -> str:
    if spi_value <= -2.0:
        return "Extreme drought"
    elif spi_value <= -1.5:
        return "Severe drought"
    elif spi_value <= -1.0:
        return "Moderate drought"
    elif spi_value < -0.5:
        return "Mildly dry"
    elif spi_value <= 0.5:
        return "Near normal"
    elif spi_value <= 1.0:
        return "Moderately wet"
    elif spi_value <= 1.5:
        return "Very wet"
    else:
        return "Extremely wet"

def classify_soil_moisture(sm_pct_FC: float) -> str:
    if sm_pct_FC < 30:
        return "Severe deficit"
    elif sm_pct_FC < 50:
        return "Deficit"
    elif sm_pct_FC < 80:
        return "Optimal"
    elif sm_pct_FC < 110:
        return "Wet"
    else:
        return "Saturated"

def classify_frost_risk(tmin: float) -> str:
    if tmin > 2:
        return "No risk"
    elif 0 < tmin <= 2:
        return "Light frost"
    elif -2 < tmin <= 0:
        return "Moderate frost"
    else:
        return "Severe frost"

def simple_yield_model(features: dict, crop: str) -> float:
    """Very simple yield model for Nevada irrigated crops (t/ha)."""
    base_yields = {
        "Alfalfa": 10.0,
        "Pasture": 8.0,
        "Small grains": 5.0,
        "Corn silage": 20.0,
        "Vegetables": 25.0,
        "Other": 6.0,
    }
    base = base_yields.get(crop, 6.0)
    seasonal_rain = features.get("seasonal_rain", 0)
    avg_sm = features.get("avg_sm", 60)
    et_fraction = features.get("et_fraction", 1.0)

    # small effect of rainfall
    rain_effect = 0.0005 * (seasonal_rain - 100)
    # soil moisture effect
    sm_effect = 0.03 * (avg_sm - 60) / 10
    # ET fraction effect: 1.0 = fully met, <1 = deficit
    et_effect = (et_fraction - 1.0) * base  # e.g. 0.9 -> -0.1 * base

    y = base + rain_effect + sm_effect + et_effect
    return max(0.0, y)

def ml_yield_model(features: dict, crop: str):
    """
    Optional ML yield model.
    Expects a scikit-learn model at data/yield_model.pkl
    with features [seasonal_rain, avg_sm, et_fraction, crop_encoded].
    If not found, falls back to simple_yield_model.
    """
    if joblib is None:
        return simple_yield_model(features, crop), False

    try:
        model = joblib.load("data/yield_model.pkl")
        # crude encoding: one-hot crop or ordinal; for now just map to integer
        crop_map = {
            "Alfalfa": 0,
            "Pasture": 1,
            "Small grains": 2,
            "Corn silage": 3,
            "Vegetables": 4,
            "Other": 5,
        }
        x = np.array([[
            features.get("seasonal_rain", 0),
            features.get("avg_sm", 60),
            features.get("et_fraction", 1.0),
            crop_map.get(crop, 5),
        ]])
        y = float(model.predict(x)[0])
        return max(0.0, y), True
    except Exception:
        return simple_yield_model(features, crop), False

def compute_irrigation_alerts(climate_df, sm_df, et_df):
    """
    Simple irrigation/drought composite indicator.
    - ET deficit (rain vs ET) over last 30 days
    - Soil moisture status
    Returns dict with status strings.
    """
    common_index = climate_df.index.intersection(sm_df.index).intersection(et_df.index)
    if len(common_index) < 10:
        return {"summary": "Insufficient data for composite alert."}

    c = climate_df.loc[common_index]
    s = sm_df.loc[common_index]
    e = et_df.loc[common_index]

    last_30 = common_index[-30:] if len(common_index) >= 30 else common_index
    rain_30 = c["prcp"].loc[last_30].sum()
    et_30 = e["et_mm"].loc[last_30].sum()

    et_deficit_30 = et_30 - rain_30
    et_fraction_30 = rain_30 / (et_30 + 1e-6)

    sm_latest = float(s["sm_pct_FC"].iloc[-1])
    sm_cat = classify_soil_moisture(sm_latest)

    if et_deficit_30 > 100 and sm_latest < 50:
        level = "High"
    elif et_deficit_30 > 50 and sm_latest < 70:
        level = "Moderate"
    else:
        level = "Low"

    summary = (
        f"Irrigation stress level: **{level}**. "
        f"30-day ET deficit: {et_deficit_30:.0f} mm (ET: {et_30:.0f}, P: {rain_30:.0f}). "
        f"Soil moisture status: **{sm_cat}** ({sm_latest:.0f}% of FC)."
    )

    return {
        "level": level,
        "et_deficit_30": et_deficit_30,
        "et_fraction_30": et_fraction_30,
        "sm_latest": sm_latest,
        "sm_cat": sm_cat,
        "summary": summary,
    }

def compute_gdd(climate_df, base_temp=BASE_TEMP_GDD):
    """
    Compute daily and cumulative growing degree days.
    """
    tmean = (climate_df["tmax"] + climate_df["tmin"]) / 2.0
    gdd_daily = (tmean - base_temp).clip(lower=0)
    gdd_cum = gdd_daily.cumsum()
    return gdd_daily, gdd_cum

def compute_heat_and_freeze_stats(climate_df):
    """
    Compute simple heat stress and freeze stats for the selected season.
    """
    heat_days_32 = (climate_df["tmax"] >= 32).sum()
    heat_days_35 = (climate_df["tmax"] >= 35).sum()
    freeze_days_0 = (climate_df["tmin"] <= 0).sum()
    return heat_days_32, heat_days_35, freeze_days_0

@st.cache_data(show_spinner=False)
def get_freeze_climatology(county_name):
    """
    Prototype freeze date climatology.
    Tries to read data/freeze_climatology.csv with columns:
      county, last_spring_freeze_doy, first_fall_freeze_doy, frost_free_period_days
    """
    try:
        df = pd.read_csv("data/freeze_climatology.csv")
        row = df.loc[df["county"] == county_name].iloc[0]
        return {
            "last_spring_doy": int(row["last_spring_freeze_doy"]),
            "first_fall_doy": int(row["first_fall_freeze_doy"]),
            "ffp_days": int(row["frost_free_period_days"]),
        }
    except Exception:
        return None

# -------------------------
# COUNTY SUMMARY
# -------------------------

@st.cache_data(show_spinner=True)
def build_county_summary(season_start, season_end):
    """
    Build a simple county-level summary of latest SPI-30 and soil moisture (%FC).
    Uses county centroids to query climate & soil data.
    """
    rows = []
    for cname, coords in NEVADA_COUNTIES.items():
        lat = coords["lat"]
        lon = coords["lon"]
        clim = get_historical_climate_nevada(lat, lon, season_start, season_end)
        sm = get_soil_moisture_nevada(lat, lon, season_start, season_end)
        et = get_et_nevada(lat, lon, season_start, season_end)

        common_idx = clim.index.intersection(sm.index).intersection(et.index)
        if len(common_idx) < 10:
            continue

        clim = clim.loc[common_idx]
        sm = sm.loc[common_idx]
        spi_30 = compute_spi_simple(clim["prcp"], scale_days=30)
        latest_spi = float(spi_30.iloc[-1])
        latest_sm = float(sm["sm_pct_FC"].iloc[-1])
        rows.append({
            "county": cname,
            "lat": lat,
            "lon": lon,
            "SPI_30d": latest_spi,
            "SPI_class": classify_spi(latest_spi),
            "SM_pct_FC": latest_sm,
            "SM_class": classify_soil_moisture(latest_sm),
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame()

# -------------------------
# MAP / LOCATION HELPERS
# -------------------------

def build_nevada_map(selected_lat, selected_lon, selected_county=None):
    """Pydeck map with Nevada county centroids and selected location."""
    county_rows = []
    for name, coords in NEVADA_COUNTIES.items():
        county_rows.append({
            "county": name,
            "lat": coords["lat"],
            "lon": coords["lon"],
            "selected": int(name == selected_county),
        })
    df_counties = pd.DataFrame(county_rows)

    df_point = pd.DataFrame([{
        "lat": selected_lat,
        "lon": selected_lon,
    }])

    county_layer = pdk.Layer(
        "ScatterplotLayer",
        data=df_counties,
        get_position="[lon, lat]",
        get_radius=15000,
        get_fill_color="[selected * 220, 140, 180]",
        pickable=True,
    )

    point_layer = pdk.Layer(
        "ScatterplotLayer",
        data=df_point,
        get_position="[lon, lat]",
        get_radius=8000,
        get_fill_color="[20, 120, 200]",
    )

    view_state = pdk.ViewState(
        latitude=selected_lat,
        longitude=selected_lon,
        zoom=6,
        pitch=0,
    )

    r = pdk.Deck(
        map_style="light",
        initial_view_state=view_state,
        layers=[county_layer, point_layer],
        tooltip={"text": "{county}"},
    )
    return r

def build_county_summary_map(df_summary):
    """Map for county summary (color by SPI-30d)."""
    if df_summary.empty:
        return None

    # Simple coloring by SPI class: dry = red, wet = blue
    def color_spi(spi):
        if spi <= -1.5:
            return [200, 50, 50]
        elif spi <= -0.5:
            return [230, 120, 80]
        elif spi <= 0.5:
            return [200, 200, 200]
        elif spi <= 1.5:
            return [100, 150, 220]
        else:
            return [50, 80, 200]

    df = df_summary.copy()
    df["color"] = df["SPI_30d"].apply(color_spi)

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df,
        get_position="[lon, lat]",
        get_radius=20000,
        get_fill_color="color",
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=39.5,
        longitude=-116.0,
        zoom=5.7,
        pitch=0,
    )

    deck = pdk.Deck(
        map_style="light",
        initial_view_state=view_state,
        layers=[layer],
        tooltip={"text": "{county}\nSPI-30d: {SPI_30d}\nSM %FC: {SM_pct_FC}"},
    )
    return deck

# -------------------------
# UI LAYOUT
# -------------------------

st.title("Nevada Drought & Frost Early Warning and Yield Forecasting Dashboard")
st.write(
    "Integrated indicators for **drought, soil moisture, frost risk, irrigation stress, "
    "GDD & heat stress, and yield forecasting** across Nevada."
)

# Sidebar – location & season
st.sidebar.header("1. Location & Season")

location_method = st.sidebar.radio(
    "Location input method",
    ["Select by county", "Manual lat/lon"],
)

if location_method == "Select by county":
    county = st.sidebar.selectbox("County", sorted(NEVADA_COUNTIES.keys()))
    lat = NEVADA_COUNTIES[county]["lat"]
    lon = NEVADA_COUNTIES[county]["lon"]
else:
    county = None
    lat = st.sidebar.number_input("Latitude", value=39.5296, format="%.4f")
    lon = st.sidebar.number_input("Longitude", value=-119.8138, format="%.4f")

this_year = date.today().year
season_start = st.sidebar.date_input(
    "Season start date",
    value=date(this_year, 3, 1),
)
season_end = st.sidebar.date_input(
    "Season end date",
    value=date.today(),
)

st.sidebar.header("2. Crop & Management")
crop = st.sidebar.selectbox(
    "Crop (for advisory & yield context)",
    ["Alfalfa", "Pasture", "Small grains", "Corn silage", "Vegetables", "Other"],
)

irrigation_fraction_input = st.sidebar.slider(
    "Approximate % of ET met by irrigation (manager estimate)",
    min_value=50,
    max_value=120,
    value=90,
    step=5,
)
user_et_fraction = irrigation_fraction_input / 100.0

base_temp_ui = st.sidebar.slider(
    "Base temperature for GDD (°C)",
    min_value=0.0,
    max_value=15.0,
    value=BASE_TEMP_GDD,
    step=0.5,
)

st.sidebar.info(
    "The dashboard first uses **online data** (ERA5/ERA5-Land via Open-Meteo, "
    "OpenET-like ET). If that fails, it uses local **preprocessed fallback** data "
    "where available."
)

# Map
st.subheader("Location overview")
map_col, info_col = st.columns([2, 1])

with map_col:
    st.pydeck_chart(build_nevada_map(lat, lon, county))

soil_par = get_soil_from_ssurgo_like(lat, lon)

with info_col:
    st.markdown(
        f"""
        **Selected location**
        - County: `{county if county else "manual"}`
        - Latitude: `{lat:.4f}`
        - Longitude: `{lon:.4f}`
        - Season: `{season_start}` to `{season_end}`
        - Crop: **{crop}**

        **Soil (SSURGO-like)**
        - Texture: `{soil_par['texture']}`
        - FC: `{soil_par['FC']:.2f}` (vol/vol)
        - PWP: `{soil_par['PWP']:.2f}` (vol/vol)
        - Root depth: `{soil_par['root_depth_mm']:.0f}` mm
        """
    )

tab_drought, tab_frost, tab_yield, tab_gdd, tab_counties = st.tabs(
    [
        "🌧️ Drought & Soil Moisture",
        "❄️ Frost & Cold Events",
        "🌾 Yield & Irrigation",
        "♨️ GDD & Heat/Freeze",
        "🗺️ County Overview",
    ]
)

# -------------------------
# DATA (shared across tabs)
# -------------------------

climate_df = get_historical_climate_nevada(lat, lon, season_start, season_end)
sm_df = get_soil_moisture_nevada(lat, lon, season_start, season_end, FC=soil_par["FC"], PWP=soil_par["PWP"])
et_df = get_et_nevada(lat, lon, season_start, season_end)

common_index = climate_df.index.intersection(sm_df.index).intersection(et_df.index)
climate_df = climate_df.loc[common_index]
sm_df = sm_df.loc[common_index]
et_df = et_df.loc[common_index]

# Precompute GDD and heat stats if data available
if len(common_index) > 0:
    gdd_daily, gdd_cum = compute_gdd(climate_df, base_temp=base_temp_ui)
    heat32, heat35, freeze0 = compute_heat_and_freeze_stats(climate_df)
else:
    gdd_daily = pd.Series(dtype=float)
    gdd_cum = pd.Series(dtype=float)
    heat32 = heat35 = freeze0 = 0

# -------------------------
# TAB 1: DROUGHT & SOIL MOISTURE
# -------------------------

with tab_drought:
    st.subheader("Meteorological Drought & Root-zone Soil Moisture")

    if len(common_index) == 0:
        st.error("No overlapping climate/soil/ET data – cannot compute drought indicators.")
    else:
        spi_30 = compute_spi_simple(climate_df["prcp"], scale_days=30)
        spi_90 = compute_spi_simple(climate_df["prcp"], scale_days=90)

        drought_df = pd.DataFrame({
            "prcp": climate_df["prcp"],
            "SPI_30d": spi_30,
            "SPI_90d": spi_90,
            "sm_pct_FC": sm_df["sm_pct_FC"],
            "sm_rootzone": sm_df["sm_rootzone"],
            "et_mm": et_df["et_mm"],
        })

        latest = drought_df.iloc[-1]
        spi_cat = classify_spi(latest["SPI_30d"])
        sm_cat = classify_soil_moisture(float(latest["sm_pct_FC"]))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("SPI-30d (current)", f"{latest['SPI_30d']:.2f}", help=spi_cat)
        c2.metric("SPI-90d (current)", f"{latest['SPI_90d']:.2f}")
        c3.metric("Soil moisture (% FC)", f"{latest['sm_pct_FC']:.0f}%", help=sm_cat)
        c4.metric("Last-day ET (mm)", f"{latest['et_mm']:.1f}")

        st.write("### SPI time series")
        st.line_chart(drought_df[["SPI_30d", "SPI_90d"]])

        st.write("### Root-zone soil moisture (% of field capacity)")
        st.line_chart(drought_df[["sm_pct_FC"]])

        st.write("### Daily ET and rainfall")
        st.area_chart(drought_df[["et_mm", "prcp"]])

        with st.expander("Extension interpretation (Nevada context)"):
            st.markdown(
                f"""
                - **SPI (30-day)** category: **{spi_cat}**  
                - **Soil moisture**: **{sm_cat}** – latest value ~{latest['sm_pct_FC']:.0f}% of FC.  
                - For **irrigated {crop}**:
                  - SPI < -1 and SM < 50% FC → increasing irrigation demand and higher drought stress.
                  - SPI near 0 but SM high → wet conditions, potential over-irrigation or poor drainage.
                """
            )

        st.caption(
            "Note: SPI uses a simple standardized rolling anomaly, not full gamma-fitting. "
            "Soil moisture FC/PWP values are from SSURGO-like lookup or defaults."
        )

# -------------------------
# TAB 2: FROST & COLD EVENTS
# -------------------------

with tab_frost:
    st.subheader("Frost Risk (Next 10 Days)")

    forecast_df = get_forecast_nevada(lat, lon, days_ahead=10)
    forecast_df["risk"] = forecast_df["tmin_fc"].apply(classify_frost_risk)

    st.write("### Frost risk summary (next 10 days)")
    risk_counts = forecast_df["risk"].value_counts()
    st.bar_chart(risk_counts)

    st.write("### Minimum temperature forecast (°C)")
    st.line_chart(forecast_df[["tmin_fc"]])

    st.write("### Forecast table")
    st.dataframe(
        forecast_df.reset_index().rename(columns={"date": "Date", "tmin_fc": "Tmin (°C)"})
    )

    if (forecast_df["tmin_fc"] <= 0).any():
        st.warning(
            f"For **{crop}**, at least one day with Tmin ≤ 0°C is forecast. "
            "Sensitive stages (emergence, heading, flowering, tender vegetables) may be at risk. "
            "Consider frost-protection or adjusting cutting/planting dates."
        )
    else:
        st.success(
            f"For **{crop}**, no days with Tmin ≤ 0°C are forecast in the next 10 days "
            "(based on available data)."
        )

    with st.expander("Thresholds used"):
        st.markdown(
            """
            - **No risk**: Tmin > 2 °C  
            - **Light frost**: 0 to 2 °C – may damage sensitive vegetables or new growth  
            - **Moderate frost**: –2 to 0 °C – risky for small grains at heading, some perennials  
            - **Severe frost**: < –2 °C – high damage potential  
            """
        )

# -------------------------
# TAB 3: YIELD & IRRIGATION
# -------------------------

with tab_yield:
    st.subheader("In-Season Yield & Irrigation Status (Prototype + ML Hook)")

    if len(common_index) == 0:
        st.error("No overlapping climate/soil/ET data – cannot compute indicators.")
    else:
        total_rain = climate_df["prcp"].sum()
        avg_sm = sm_df["sm_pct_FC"].mean()
        total_et = et_df["et_mm"].sum()
        # ET fraction from weather data (precip only) + user irrigation estimate
        met_et = total_rain + (user_et_fraction - 1.0) * total_et
        et_fraction = met_et / (total_et + 1e-6)

        c1, c2, c3 = st.columns(3)
        c1.metric("Seasonal rainfall (mm)", f"{total_rain:.0f}")
        c2.metric("Seasonal ET (mm)", f"{total_et:.0f}")
        c3.metric("Avg soil moisture (% FC)", f"{avg_sm:.0f}%")

        # Composite irrigation/drought alert
        alerts = compute_irrigation_alerts(climate_df, sm_df, et_df)

        st.write("### Irrigation & drought alert")
        st.markdown(alerts["summary"])

        if alerts["level"] == "High":
            st.error(
                "High irrigation stress – consider increasing irrigation frequency/amount, "
                "or revisiting system capacity and scheduling."
            )
        elif alerts["level"] == "Moderate":
            st.warning(
                "Moderate irrigation stress – monitor crops closely, stress may emerge on lighter soils."
            )
        else:
            st.success(
                "Low irrigation stress based on ET deficit and soil moisture indicators."
            )

        # Yield estimate
        st.write("### Yield forecast (rule-based vs ML, if available)")

        features = {
            "seasonal_rain": float(total_rain),
            "avg_sm": float(avg_sm),
            "et_fraction": float(et_fraction),
        }

        y_rule = simple_yield_model(features, crop)
        y_ml, used_ml = ml_yield_model(features, crop)

        base_defaults = {
            "Alfalfa": 10.0,
            "Pasture": 8.0,
            "Small grains": 5.0,
            "Corn silage": 20.0,
            "Vegetables": 25.0,
            "Other": 6.0,
        }
        ref_default = float(base_defaults.get(crop, 6.0))

        col1, col2, col3 = st.columns(3)
        col1.metric(f"Rule-based yield for {crop} (t/ha)", f"{y_rule:.2f}")
        col2.metric(
            f"{'ML yield' if used_ml else 'ML yield (fallback to rule-based)'} (t/ha)",
            f"{y_ml:.2f}",
        )

        ref_yield = col3.number_input(
            f"Long-term average yield for this {crop} field (t/ha)",
            value=ref_default,
            min_value=0.0,
        )
        diff_pct = (y_ml - ref_yield) / (ref_yield + 1e-6) * 100
        col3.metric("vs. long-term average (ML or fallback)", f"{diff_pct:+.1f}%")

        with st.expander("How to turn this into a calibrated Nevada ML model"):
            st.markdown(
                """
                1. Assemble **field-level yield data** for key Nevada crops (alfalfa, corn silage,
                   small grains, vegetables) with:
                   - Seasonal ET (OpenET ETa or ETref × Kc)  
                   - Irrigation applied, soil type (SSURGO), planting/harvest dates  
                2. Fit regression/ML models (RF/XGBoost) to predict yield from:
                   - ET fraction (ET met / ET demand)  
                   - GDD, heat stress days, frost events  
                   - Soil water deficit indicators  
                3. Save the trained model as `data/yield_model.pkl` (joblib) with inputs:
                   [seasonal_rain, avg_sm, et_fraction, crop_encoded].
                4. The dashboard will automatically load and use it when available.
                """
            )

    st.caption(
        "Current yield and irrigation modules are prototypes designed for Extension demos. "
        "They are intentionally simple and transparent, with a hook for ML models."
    )

# -------------------------
# TAB 4: GDD & HEAT/FREEZE
# -------------------------

with tab_gdd:
    st.subheader("Growing Degree Days, Heat Stress & Freeze Events")

    if len(common_index) == 0:
        st.error("No climate data available for GDD and heat/freezes.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Season total GDD", f"{gdd_cum.iloc[-1]:.0f}")
        c2.metric("Heat stress days (Tmax ≥ 32°C)", f"{heat32}")
        c3.metric("Severe heat days (Tmax ≥ 35°C)", f"{heat35}")

        st.write("### Cumulative GDD")
        gdd_df = pd.DataFrame({"GDD_cum": gdd_cum})
        st.line_chart(gdd_df)

        st.write("### Daily mean temperature vs base")
        tmean = (climate_df["tmax"] + climate_df["tmin"]) / 2.0
        temp_df = pd.DataFrame({
            "Tmean": tmean,
            f"GDD_base_{base_temp_ui}": gdd_daily,
        })
        st.line_chart(temp_df)

        st.write("### Freeze days in this season (Tmin ≤ 0°C)")
        st.metric("Number of freeze days", f"{freeze0}")

        if county:
            clim = get_freeze_climatology(county)
            if clim is not None:
                st.write("### Freeze date climatology (county-based)")
                st.markdown(
                    f"""
                    - Last spring freeze (climatological): DOY **{clim['last_spring_doy']}**  
                    - First fall freeze (climatological): DOY **{clim['first_fall_doy']}**  
                    - Frost-free period: **{clim['ffp_days']} days**  
                    """
                )
            else:
                st.info(
                    "No county-based freeze climatology file found "
                    "(expected `data/freeze_climatology.csv`)."
                )
        else:
            st.info(
                "Freeze date climatology is shown when a county is selected. "
                "For manual lat/lon, you can still interpret in-season freezes above."
            )

        with st.expander("How to refine GDD and freeze metrics"):
            st.markdown(
                """
                - Use crop-specific base temperatures (e.g., 5 °C for small grains, 10 °C for corn).  
                - Add phenology thresholds (emergence, jointing, heading, flowering) based on cumulative GDD.  
                - Build true 30-year freeze climatology by county from PRISM or local stations and store in
                  `data/freeze_climatology.csv`.  
                """
            )

# -------------------------
# TAB 5: COUNTY OVERVIEW
# -------------------------

with tab_counties:
    st.subheader("County-level Drought & Soil Moisture Overview")

    st.caption(
        "This view summarizes current SPI-30 and soil moisture status at county centroids. "
        "It uses the same ERA5/ERA5-Land data as the location view and is cached for speed."
    )

    if season_start >= season_end:
        st.error("Season start must be before season end to build county summary.")
    else:
        summary_df = build_county_summary(season_start, season_end)

        if summary_df.empty:
            st.warning("Could not build county summary (insufficient data).")
        else:
            map_obj = build_county_summary_map(summary_df)
            if map_obj is not None:
                st.pydeck_chart(map_obj)

            st.write("### County summary table")
            st.dataframe(
                summary_df[["county", "SPI_30d", "SPI_class", "SM_pct_FC", "SM_class"]]
                .sort_values("county")
                .reset_index(drop=True)
            )

            with st.expander("Extension notes for county summary"):
                st.markdown(
                    """
                    - **SPI-30d**: short-term meteorological drought/wetness indicator.  
                    - **SM % FC**: approximate root-zone soil moisture as % of field capacity.  
                    - This view can be used in Extension meetings to:
                      - Identify counties under severe or moderate drought stress  
                      - Target irrigation/fallow or drought advisory messaging  
                      - Compare irrigation demand across basins  
                    """
                )
