import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

try:
    API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")
except Exception:
    API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
DATA_CSV_PATH = BASE_DIR / "dataset" / "processed" / "aligned_crop_weather.csv"

DISTRICT_INFO = {
    "Purba Medinipur": {"state": "West Bengal", "lat": 22.0667, "lon": 88.0698},
    "Bardhaman":       {"state": "West Bengal", "lat": 23.2324, "lon": 87.8615},
    "Ludhiana":        {"state": "Punjab",      "lat": 30.9010, "lon": 75.8573},
    "Karnal":          {"state": "Haryana",     "lat": 29.6857, "lon": 76.9905},
    "Nashik":          {"state": "Maharashtra", "lat": 19.9975, "lon": 73.7898},
}

CROP_BENCHMARKS = {
    "Rice":   {"avg": 3.4,  "max": 6.0,  "opt_rain": 1100.0, "opt_temp": 27.0},
    "Wheat":  {"avg": 4.2,  "max": 7.0,  "opt_rain": 220.0,  "opt_temp": 18.0},
    "Maize":  {"avg": 3.1,  "max": 5.5,  "opt_rain": 650.0,  "opt_temp": 25.0},
    "Potato": {"avg": 21.0, "max": 32.0, "opt_rain": 180.0,  "opt_temp": 17.5},
}

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

DEFAULT_WEATHER = {
    "Kharif": [
        {"Month": "Jun", "Temperature": 30.5, "Rainfall": 220.0, "Humidity": 78.0, "Wind_Speed": 3.2, "Pressure": 100.1, "Solar_Radiation": 16.5, "Sunshine_Hours": 7.4},
        {"Month": "Jul", "Temperature": 29.0, "Rainfall": 310.0, "Humidity": 85.0, "Wind_Speed": 3.5, "Pressure": 100.0, "Solar_Radiation": 14.2, "Sunshine_Hours": 6.3},
        {"Month": "Aug", "Temperature": 28.8, "Rainfall": 290.0, "Humidity": 84.0, "Wind_Speed": 3.1, "Pressure": 100.2, "Solar_Radiation": 14.8, "Sunshine_Hours": 6.6},
        {"Month": "Sep", "Temperature": 28.2, "Rainfall": 210.0, "Humidity": 81.0, "Wind_Speed": 2.7, "Pressure": 100.4, "Solar_Radiation": 16.0, "Sunshine_Hours": 7.2},
        {"Month": "Oct", "Temperature": 26.5, "Rainfall": 85.0,  "Humidity": 72.0, "Wind_Speed": 2.1, "Pressure": 100.8, "Solar_Radiation": 18.2, "Sunshine_Hours": 8.4},
        {"Month": "Nov", "Temperature": 22.8, "Rainfall": 25.0,  "Humidity": 64.0, "Wind_Speed": 1.8, "Pressure": 101.2, "Solar_Radiation": 19.0, "Sunshine_Hours": 8.8},
    ],
    "Rabi": [
        {"Month": "Nov", "Temperature": 21.5, "Rainfall": 20.0, "Humidity": 62.0, "Wind_Speed": 1.9, "Pressure": 101.2, "Solar_Radiation": 17.5, "Sunshine_Hours": 8.2},
        {"Month": "Dec", "Temperature": 17.2, "Rainfall": 15.0, "Humidity": 65.0, "Wind_Speed": 2.0, "Pressure": 101.4, "Solar_Radiation": 15.8, "Sunshine_Hours": 7.5},
        {"Month": "Jan", "Temperature": 15.5, "Rainfall": 28.0, "Humidity": 68.0, "Wind_Speed": 2.2, "Pressure": 101.5, "Solar_Radiation": 16.2, "Sunshine_Hours": 7.6},
        {"Month": "Feb", "Temperature": 18.6, "Rainfall": 32.0, "Humidity": 60.0, "Wind_Speed": 2.4, "Pressure": 101.2, "Solar_Radiation": 19.0, "Sunshine_Hours": 8.9},
        {"Month": "Mar", "Temperature": 23.8, "Rainfall": 25.0, "Humidity": 52.0, "Wind_Speed": 2.6, "Pressure": 100.9, "Solar_Radiation": 21.5, "Sunshine_Hours": 9.8},
        {"Month": "Apr", "Temperature": 28.4, "Rainfall": 35.0, "Humidity": 48.0, "Wind_Speed": 2.8, "Pressure": 100.6, "Solar_Radiation": 23.0, "Sunshine_Hours": 10.4},
    ],
}

NAV_ITEMS = [
    ("Dashboard", "📊 Dashboard"),
    ("Forecast",  "🌾 Forecast"),
    ("Benchmarks", "📈 Benchmarks"),
    ("XAI",       "🧠 XAI Lab"),
    ("History",   "🗂️ History"),
    ("Batch",     "📁 Batch CSV"),
]

st.set_page_config(
    page_title="AgriCast AI — Precision Crop Yield Platform",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dashboard"
if "dark_mode_toggle" not in st.session_state:
    st.session_state["dark_mode_toggle"] = False

dark_mode = st.session_state["dark_mode_toggle"]

# Theme Tokens
if dark_mode:
    T = {
        "bg": "#0A1310",
        "card": "#111F1A",
        "subcard": "#172A23",
        "border": "#223A31",
        "text": "#ECF5F0",
        "muted": "#9AB3A7",
        "sec_btn_bg": "#172A23",
        "sec_btn_hover": "#203930",
        "banner_bg": "linear-gradient(90deg, #132C23 0%, #18372C 100%)",
        "banner_border": "#245744",
        "land": "#1A2E26",
        "ocean": "#0E1A15",
        "country": "#355347",
        "plotly_tpl": "plotly_dark",
    }
else:
    T = {
        "bg": "#F3F7F5",
        "card": "#FFFFFF",
        "subcard": "#F6FAF8",
        "border": "#E1EAE5",
        "text": "#13221B",
        "muted": "#5A6F65",
        "sec_btn_bg": "#F1F6F3",
        "sec_btn_hover": "#E2EFE8",
        "banner_bg": "linear-gradient(90deg, #E7F6F0 0%, #F4FBF8 100%)",
        "banner_border": "#C5E8DA",
        "land": "#EEF4F1",
        "ocean": "#F8FAFC",
        "country": "#CBD5E1",
        "plotly_tpl": "plotly_white",
    }

# --- NAVBAR + ROUNDED BUTTONS + CARD CSS ---
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600&display=swap');

    :root {{
        --bg: {T['bg']};
        --card: {T['card']};
        --subcard: {T['subcard']};
        --border: {T['border']};
        --text: {T['text']};
        --muted: {T['muted']};
    }}
    [data-testid="stAppViewContainer"], .stApp {{
        background-color: var(--bg) !important;
        color: var(--text) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    h1, h2, h3, h4 {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--text);
    }}
    label, .stMarkdown p, .stCaption, [data-testid="stWidgetLabel"] p {{
        color: var(--text) !important;
    }}
    #MainMenu, footer, header[data-testid="stHeader"] {{
        visibility: hidden;
        height: 0px;
    }}
    .block-container {{
        padding-top: 0.75rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }}
    /* Card Styling */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: var(--card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 18px !important;
        padding: 1.05rem 1.25rem !important;
        box-shadow: 0 6px 22px rgba(0, 0, 0, 0.06);
    }}
    /* ALL Buttons -> Pill-Rounded Shape */
    div.stButton > button, div.stDownloadButton > button {{
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.87rem !important;
        padding: 0.48rem 1.2rem !important;
        transition: all 0.18s ease !important;
    }}
    div.stButton > button[kind="secondary"], div.stDownloadButton > button {{
        background-color: {T['sec_btn_bg']} !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
    }}
    div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button:hover {{
        background-color: {T['sec_btn_hover']} !important;
        border-color: #1B7F5C !important;
        transform: translateY(-1px);
    }}
    div.stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #1B7F5C 0%, #125B41 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 6px 16px rgba(27, 127, 92, 0.28) !important;
    }}
    div.stButton > button[kind="primary"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 8px 22px rgba(27, 127, 92, 0.36) !important;
    }}
    /* Navbar Brand */
    .nav-brand {{
        display: flex;
        align-items: center;
        gap: 0.55rem;
        padding-top: 0.25rem;
    }}
    .nav-logo {{
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: linear-gradient(135deg, #10B981 0%, #0F6B4C 100%);
        color: #FFFFFF !important;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.05rem;
        font-weight: 800;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);
    }}
    .nav-title {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 800;
        font-size: 1.08rem;
        color: var(--text);
        line-height: 1.1;
    }}
    .nav-sub {{
        font-size: 0.68rem;
        color: var(--muted);
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }}
    /* Compact Hero Strip */
    .hero-strip {{
        background: radial-gradient(circle at 88% 20%, rgba(52, 211, 153, 0.25), transparent 45%),
                    linear-gradient(135deg, #092C22 0%, #124E3B 55%, #1B7A5A 100%);
        color: #FFFFFF !important;
        padding: 1.35rem 1.85rem;
        border-radius: 18px;
        margin: 0.65rem 0 1.15rem 0;
        box-shadow: 0 12px 28px rgba(9, 44, 34, 0.18);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }}
    .hero-strip p, .hero-strip div, .hero-strip span {{ color: #FFFFFF !important; }}
    .hero-h {{ font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.45rem; font-weight: 800; margin: 0; }}
    .hero-p {{ font-size: 0.88rem; opacity: 0.86; margin: 0.25rem 0 0 0; }}
    .status-chip {{
        padding: 0.4rem 0.95rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.24);
    }}
    /* KPI Cards */
    .kpi-card {{
        background: var(--subcard);
        border: 1px solid var(--border);
        border-top: 4px solid #1B7F5C;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        transition: transform 0.16s ease;
    }}
    .kpi-card:hover {{ transform: translateY(-2px); }}
    .kpi-label {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); font-weight: 700; margin-bottom: 0.25rem; }}
    .kpi-value {{ font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.55rem; font-weight: 800; color: var(--text); margin: 0; }}
    .kpi-note {{ font-size: 0.78rem; color: var(--muted); margin-top: 0.2rem; }}

    .pill-row {{ display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.5rem; }}
    .pill {{ font-size: 0.74rem; font-weight: 600; padding: 0.24rem 0.7rem; border-radius: 999px; }}
    .pill-green {{ background: #E6F7F0; color: #0F6B4C !important; border: 1px solid #BCE8D6; }}
    .pill-amber {{ background: #FEF3C7; color: #92400E !important; border: 1px solid #FDE68A; }}
    .pill-red   {{ background: #FEE2E2; color: #991B1B !important; border: 1px solid #FECACA; }}

    .weather-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.7rem; margin-top: 0.75rem; }}
    .w-stat {{ background: var(--subcard); border: 1px solid var(--border); border-radius: 12px; padding: 0.6rem 0.85rem; }}
    .w-stat-label {{ font-size: 0.7rem; color: var(--muted); font-weight: 600; text-transform: uppercase; }}
    .w-stat-val {{ font-size: 1.02rem; font-weight: 700; color: var(--text); margin-top: 0.12rem; }}

    .prod-banner {{
        background: {T['banner_bg']};
        border: 1px solid {T['banner_border']};
        border-left: 5px solid #1B7F5C;
        border-radius: 14px;
        padding: 0.95rem 1.3rem;
        margin: 0.95rem 0;
        color: var(--text);
        font-size: 0.96rem;
    }}
    .advisory-box {{
        background: var(--subcard);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.82rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.86rem;
        color: var(--text);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=120)
def load_historical_data() -> pd.DataFrame:
    if DATA_CSV_PATH.exists():
        return pd.read_csv(DATA_CSV_PATH)
    return pd.DataFrame()


def fetch_api_status():
    try:
        health = requests.get(f"{API_URL}/health", timeout=2.5).json()
        hist = requests.get(f"{API_URL}/history", params={"limit": 200}, timeout=2.5).json()
        metrics = requests.get(f"{API_URL}/metrics", timeout=2.5).json()
        return True, health, len(hist.get("records", [])), metrics
    except Exception:
        return False, {}, 0, {}


def fetch_live_nasa_season_weather(district: str, season: str) -> pd.DataFrame:
    info = DISTRICT_INFO[district]
    params = {
        "parameters": "T2M,PRECTOTCORR,RH2M,WS2M,PS,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": info["lon"],
        "latitude": info["lat"],
        "start": 2023,
        "end": 2024,
        "format": "JSON",
    }
    resp = requests.get(NASA_POWER_URL, params=params, timeout=20)
    resp.raise_for_status()
    pdata = resp.json()["properties"]["parameter"]
    ym_keys = (
        ["202311", "202312", "202401", "202402", "202403", "202404"]
        if season == "Rabi"
        else ["202406", "202407", "202408", "202409", "202410", "202411"]
    )
    rows = []
    for ym in ym_keys:
        m_num = int(ym[4:6])
        def _val(key: str) -> float:
            v = pdata.get(key, {}).get(ym, -999.0)
            return np.nan if v <= -900 else float(v)

        solar = _val("ALLSKY_SFC_SW_DWN")
        rain_day = _val("PRECTOTCORR")
        sunshine = float(np.clip((solar / 25.0) * 11.5, 2.5, 12.5)) if not np.isnan(solar) else np.nan
        rows.append({
            "Month": MONTH_NAMES[m_num],
            "Temperature": _val("T2M"),
            "Rainfall": rain_day * 30.4 if not np.isnan(rain_day) else np.nan,
            "Humidity": _val("RH2M"),
            "Wind_Speed": _val("WS2M"),
            "Pressure": _val("PS"),
            "Solar_Radiation": solar,
            "Sunshine_Hours": sunshine,
        })
    df = pd.DataFrame(rows)
    num_cols = [c for c in df.columns if c != "Month"]
    df[num_cols] = df[num_cols].interpolate(limit_direction="both").round(2)
    return df


def apply_weather_preset(season: str, mode: str) -> pd.DataFrame:
    df = pd.DataFrame(DEFAULT_WEATHER[season]).copy()
    if mode == "drought":
        df["Rainfall"] = (df["Rainfall"] * 0.60).round(1)
        df["Humidity"] = (df["Humidity"] - 10.0).clip(20, 95).round(1)
        df["Temperature"] = (df["Temperature"] + 1.5).round(1)
    elif mode == "heatwave":
        df["Temperature"] = (df["Temperature"] + 3.5).round(1)
        df["Solar_Radiation"] = (df["Solar_Radiation"] + 2.2).round(1)
        df["Humidity"] = (df["Humidity"] - 7.0).clip(20, 95).round(1)
    elif mode == "monsoon":
        df["Rainfall"] = (df["Rainfall"] * 1.45).round(1)
        df["Humidity"] = (df["Humidity"] + 8.0).clip(25, 98).round(1)
        df["Solar_Radiation"] = (df["Solar_Radiation"] - 2.0).clip(7, 30).round(1)
    return df


def compute_soil_health(n: float, p: float, k: float, moisture: float, ph: float):
    npk_score = min(100.0, ((n / 100.0) + (p / 60.0) + (k / 70.0)) / 3.0 * 88.0)
    ph_score = max(0.0, 100.0 - abs(ph - 6.6) * 32.0)
    moist_score = max(0.0, 100.0 - abs(moisture - 38.0) * 2.2)
    overall = round(0.45 * npk_score + 0.30 * ph_score + 0.25 * moist_score, 1)

    tags = []
    if 6.0 <= ph <= 7.3:
        tags.append(("Optimal Soil pH", "pill-green"))
    elif ph < 6.0:
        tags.append(("Acidic Soil — Liming Tip", "pill-amber"))
    else:
        tags.append(("Alkaline Soil — Gypsum Tip", "pill-amber"))

    if moisture < 25:
        tags.append(("Low Soil Moisture", "pill-red"))
    elif moisture > 55:
        tags.append(("Drainage Watch", "pill-amber"))
    else:
        tags.append(("Balanced Moisture", "pill-green"))

    tags.append(("Nitrogen Deficient", "pill-amber") if n < 55 else ("Healthy NPK Base", "pill-green"))
    return overall, tags


def build_agronomic_advisories(crop: str, weather_df: pd.DataFrame, n: float, ph: float, moisture: float):
    bench = CROP_BENCHMARKS[crop]
    total_rain = float(weather_df["Rainfall"].sum())
    peak_temp = float(weather_df["Temperature"].max())
    tips = []
    if total_rain < bench["opt_rain"] * 0.72:
        tips.append("💧 **Supplemental Irrigation Needed**: Seasonal rainfall is below crop demand; schedule critical-stage irrigation.")
    elif total_rain > bench["opt_rain"] * 1.35:
        tips.append("🌧️ **Waterlogging Risk**: Elevated rainfall detected; keep field drainage channels clear.")
    else:
        tips.append("✅ **Favorable Rainfall Window**: Cumulative rainfall aligns well with seasonal crop needs.")
    if peak_temp > bench["opt_temp"] + 6.5:
        tips.append(f"🌡️ **Heat-Stress Alert**: Peak temperature ({peak_temp:.1f}°C) exceeds comfort band for {crop}.")
    if ph < 5.8 or ph > 7.6:
        tips.append(f"🧪 **pH Correction**: Soil pH ({ph:.1f}) sits outside the ideal 6.0–7.2 nutrient-uptake range.")
    if n < 55:
        tips.append("🌱 **Nutrient Boost**: Low Nitrogen levels may cap vegetative growth; consider split urea or compost.")
    if moisture < 24:
        tips.append("🪴 **Pre-Sowing Moisture**: Low soil moisture detected; pre-irrigation prior to germination helps.")
    return tips


def render_kpi(label: str, value: str, note: str, accent: str = "#1B7F5C"):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ================= TOP NAVBAR =================
with st.container(border=True):
    nav_cols = st.columns([1.85, 1, 1, 1.05, 0.95, 0.95, 1.05, 1.05], vertical_alignment="center")
    with nav_cols[0]:
        st.markdown(
            """
            <div class="nav-brand">
                <div class="nav-logo">🌾</div>
                <div>
                    <div class="nav-title">AgriCast AI</div>
                    <div class="nav-sub">Yield Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for idx, (page_key, label) in enumerate(NAV_ITEMS):
        with nav_cols[idx + 1]:
            btn_type = "primary" if st.session_state["active_page"] == page_key else "secondary"
            if st.button(label, key=f"nav_{page_key}", type=btn_type, use_container_width=True):
                st.session_state["active_page"] = page_key
                st.rerun()

    with nav_cols[-1]:
        st.toggle("🌙 Dark", key="dark_mode_toggle")

api_ok, health_data, logged_count, live_metrics = fetch_api_status()
page = st.session_state["active_page"]

# Context-aware compact hero banner
HERO_COPY = {
    "Dashboard":  ("Agricultural Analytics Dashboard", "Explore multi-year crop yield trends, regional climate impact, and live AI model performance."),
    "Forecast":   ("Pre-Harvest Yield Forecast Studio", "Simulate seasonal weather or pull live NASA POWER satellite data for instant LSTM + SHAP forecasts."),
    "Benchmarks": ("Model Performance Benchmarks", "Compare Multi-Input LSTM against 5 traditional ML baselines on the chronological test split."),
    "XAI":        ("Explainable AI (XAI) Lab", "Inspect global TreeSHAP feature importance and month-by-month LSTM weather sensitivity."),
    "History":    ("Prediction History & Audit Trail", "Filter, visualize, and export all logged forecasts stored in your database."),
    "Batch":      ("Batch CSV Field Scoring", "Upload multiple fields at once to run automated yield forecasts and export scored spreadsheets."),
}
h_title, h_sub = HERO_COPY[page]
status_text = f"● API Online • v{health_data.get('model_version', '1.0.0')} • {logged_count} Forecasts" if api_ok else "● API Offline — Start FastAPI"

st.markdown(
    f"""
    <div class="hero-strip">
        <div>
            <p class="hero-h">{h_title}</p>
            <p class="hero-p">{h_sub}</p>
        </div>
        <div class="status-chip">{status_text}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ================= PAGE 1: INTERACTIVE DASHBOARD =================
if page == "Dashboard":
    hist_df = load_historical_data()

    if hist_df.empty:
        st.warning("Processed dataset not found. Run `python -m preprocessing.pipeline` first.")
    else:
        # Interactive Filter Bar
        with st.container(border=True):
            f1, f2, f3, f4 = st.columns([1.3, 1.3, 1, 1.4])
            all_districts = sorted(hist_df["District"].unique())
            all_crops = sorted(hist_df["Crop"].unique())
            all_seasons = ["All"] + sorted(hist_df["Season"].unique())
            min_yr, max_yr = int(hist_df["Year"].min()), int(hist_df["Year"].max())

            sel_districts = f1.multiselect("Districts", all_districts, default=all_districts)
            sel_crops = f2.multiselect("Crops", all_crops, default=all_crops)
            sel_season = f3.selectbox("Season", all_seasons)
            yr_range = f4.slider("Year Range", min_yr, max_yr, (min_yr, max_yr))

        fdf = hist_df[
            hist_df["District"].isin(sel_districts)
            & hist_df["Crop"].isin(sel_crops)
            & hist_df["Year"].between(yr_range[0], yr_range[1])
        ]
        if sel_season != "All":
            fdf = fdf[fdf["Season"] == sel_season]

        # Executive KPI Row
        best_r2 = max((m["R2"] for m in live_metrics.values()), default=0.984)
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi("Dataset Records", f"{len(fdf):,}", f"{yr_range[0]}–{yr_range[1]} filtered", "#10B981")
        with k2:
            avg_y = f"{fdf['Yield'].mean():.2f} t/ha" if not fdf.empty else "—"
            render_kpi("Average Yield", avg_y, "Across selected crops", "#3B82F6")
        with k3:
            avg_r = f"{fdf['Season_Total_Rainfall'].mean():,.0f} mm" if not fdf.empty else "—"
            render_kpi("Mean Season Rain", avg_r, "Growing-window rainfall", "#14B8A6")
        with k4:
            render_kpi("Top Model R²", f"{best_r2:.4f}", f"{logged_count} live forecasts logged", "#F59E0B")

        st.markdown("")
        if fdf.empty:
            st.info("No records match your current filter selection.")
        else:
            row1_l, row1_r = st.columns([1.35, 1], gap="medium")
            with row1_l:
                with st.container(border=True):
                    trend_df = fdf.groupby(["Year", "Crop"], as_index=False)["Yield"].mean()
                    fig_trend = px.line(
                        trend_df, x="Year", y="Yield", color="Crop", markers=True,
                        title="Historical Yield Trend by Crop (tonnes / hectare)",
                        template=T["plotly_tpl"],
                    )
                    fig_trend.update_layout(height=340, margin=dict(l=10, r=10, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_trend, use_container_width=True)

            with row1_r:
                with st.container(border=True):
                    dist_df = fdf.groupby(["District", "Crop"], as_index=False)["Yield"].mean()
                    fig_dist = px.bar(
                        dist_df, x="District", y="Yield", color="Crop", barmode="group",
                        title="District-Wise Average Yield Comparison",
                        template=T["plotly_tpl"],
                    )
                    fig_dist.update_layout(height=340, margin=dict(l=10, r=10, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_dist, use_container_width=True)

            row2_l, row2_r = st.columns([1.15, 1], gap="medium")
            with row2_l:
                with st.container(border=True):
                    fig_scat = px.scatter(
                        fdf, x="Season_Total_Rainfall", y="Yield", color="Crop", size="Area",
                        hover_data=["District", "Year", "Season_Mean_Temp"],
                        title="Climate Impact Explorer: Seasonal Rainfall vs. Yield",
                        labels={"Season_Total_Rainfall": "Total Seasonal Rainfall (mm)", "Yield": "Yield (t/ha)"},
                        template=T["plotly_tpl"],
                    )
                    fig_scat.update_layout(height=350, margin=dict(l=10, r=10, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_scat, use_container_width=True)

            with row2_r:
                with st.container(border=True):
                    geo_agg = fdf.groupby("District", as_index=False).agg(Avg_Yield=("Yield", "mean"), Avg_Rain=("Season_Total_Rainfall", "mean"))
                    geo_agg["lat"] = geo_agg["District"].map(lambda d: DISTRICT_INFO.get(d, {}).get("lat"))
                    geo_agg["lon"] = geo_agg["District"].map(lambda d: DISTRICT_INFO.get(d, {}).get("lon"))
                    geo_agg = geo_agg.dropna(subset=["lat", "lon"])

                    fig_map = px.scatter_geo(
                        geo_agg, lat="lat", lon="lon", hover_name="District",
                        size="Avg_Yield", color="Avg_Rain",
                        color_continuous_scale="Tealgrn",
                        hover_data={"Avg_Yield": ":.2f", "Avg_Rain": ":.0f", "lat": False, "lon": False},
                        title="Regional Yield & Rainfall Map",
                        scope="asia",
                        template=T["plotly_tpl"],
                    )
                    fig_map.update_geos(
                        lataxis_range=[7, 36], lonaxis_range=[68, 98],
                        showcountries=True, countrycolor=T["country"],
                        showland=True, landcolor=T["land"],
                        showocean=True, oceancolor=T["ocean"],
                        bgcolor="rgba(0,0,0,0)",
                    )
                    fig_map.update_layout(height=350, margin=dict(l=0, r=0, t=42, b=0), paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_map, use_container_width=True)


# ================= PAGE 2: FORECAST STUDIO =================
elif page == "Forecast":
    top_left, top_right = st.columns([1.2, 1], gap="medium")

    with top_left:
        with st.container(border=True):
            st.markdown("#### 1. Field & Crop Configuration")
            c1, c2, c3 = st.columns(3)
            with c1:
                district = st.selectbox("Monitoring District", list(DISTRICT_INFO.keys()))
                area = st.number_input("Area (hectares)", min_value=1.0, value=12000.0, step=500.0)
            with c2:
                state = DISTRICT_INFO[district]["state"]
                st.text_input("State", value=state, disabled=True)
                prev_yield = st.number_input("Prev Year Yield (0 = auto)", min_value=0.0, value=0.0, step=0.1)
            with c3:
                crop = st.selectbox("Target Crop", list(CROP_BENCHMARKS.keys()))
                default_season = "Rabi" if crop in ("Wheat", "Potato") else "Kharif"
                season = st.selectbox("Season", ["Kharif", "Rabi"], index=0 if default_season == "Kharif" else 1)

        with st.container(border=True):
            st.markdown("#### 2. Soil Nutrient & Moisture Profile")
            s_left, s_right = st.columns([1.35, 1], gap="medium")
            with s_left:
                n_col, p_col, k_col = st.columns(3)
                nitrogen = n_col.slider("Nitrogen (N)", 10.0, 150.0, 85.0)
                phosphorus = p_col.slider("Phosphorus (P)", 10.0, 100.0, 48.0)
                potassium = k_col.slider("Potassium (K)", 10.0, 120.0, 55.0)
                m_col, ph_col = st.columns(2)
                soil_moisture = m_col.slider("Soil Moisture (%)", 10.0, 70.0, 38.0)
                soil_ph = ph_col.slider("Soil pH", 4.5, 9.0, 6.5, step=0.1)

                soil_score, soil_tags = compute_soil_health(nitrogen, phosphorus, potassium, soil_moisture, soil_ph)
                pills_html = "".join(f"<span class='pill {cls}'>{txt}</span>" for txt, cls in soil_tags)
                st.markdown(f"<div class='pill-row'>{pills_html}</div>", unsafe_allow_html=True)

            with s_right:
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=soil_score,
                    title={"text": "Soil Health Index", "font": {"size": 14, "color": T["text"]}},
                    number={"suffix": "/100", "font": {"size": 24, "color": T["text"]}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": T["muted"]},
                        "bar": {"color": "#10B981"},
                        "steps": [
                            {"range": [0, 45], "color": "rgba(239, 68, 68, 0.25)"},
                            {"range": [45, 72], "color": "rgba(245, 158, 11, 0.25)"},
                            {"range": [72, 100], "color": "rgba(34, 197, 94, 0.25)"},
                        ],
                    },
                ))
                gauge.update_layout(height=210, margin=dict(l=12, r=12, t=35, b=5), paper_bgcolor="rgba(0,0,0,0)", template=T["plotly_tpl"])
                st.plotly_chart(gauge, use_container_width=True)

    with top_right:
        with st.container(border=True):
            st.markdown("#### Regional Weather Station Map")
            map_df = pd.DataFrame([
                {
                    "District": d, "State": info["state"], "lat": info["lat"], "lon": info["lon"],
                    "Status": "Selected" if d == district else "Station",
                    "Size": 20 if d == district else 10,
                }
                for d, info in DISTRICT_INFO.items()
            ])
            map_fig = px.scatter_geo(
                map_df, lat="lat", lon="lon", hover_name="District",
                hover_data={"State": True, "lat": False, "lon": False, "Size": False},
                color="Status", size="Size",
                color_discrete_map={"Selected": "#10B981", "Station": "#94A3B8"},
                scope="asia", template=T["plotly_tpl"],
            )
            map_fig.update_geos(
                lataxis_range=[7, 36], lonaxis_range=[68, 98],
                showcountries=True, countrycolor=T["country"],
                showland=True, landcolor=T["land"],
                showocean=True, oceancolor=T["ocean"],
                bgcolor="rgba(0,0,0,0)",
            )
            map_fig.update_layout(height=445, margin=dict(l=0, r=0, t=5, b=0), legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(map_fig, use_container_width=True)

    with st.container(border=True):
        st.markdown(f"#### 3. 6-Month Growing-Season Weather Studio ({season})")
        if st.session_state.get("active_season") != season:
            st.session_state["active_season"] = season
            st.session_state["weather_df"] = apply_weather_preset(season, "normal")
            st.session_state["active_preset"] = "Normal Season"

        pr1, pr2, pr3, pr4, pr5 = st.columns([1.4, 1, 1.15, 1.1, 1.2])
        if pr1.button("🛰️ Live NASA Weather", use_container_width=True):
            with st.spinner(f"Fetching NASA POWER climate data for {district}..."):
                try:
                    st.session_state["weather_df"] = fetch_live_nasa_season_weather(district, season)
                    st.session_state["active_preset"] = f"NASA POWER Live ({district})"
                    st.toast(f"Loaded NASA POWER weather for {district} ({season})!", icon="🛰️")
                except Exception as exc:
                    st.error(f"NASA POWER fetch failed: {exc}")
        if pr2.button("Normal", use_container_width=True):
            st.session_state["weather_df"] = apply_weather_preset(season, "normal")
            st.session_state["active_preset"] = "Normal Season"
        if pr3.button("Drought (-40%)", use_container_width=True):
            st.session_state["weather_df"] = apply_weather_preset(season, "drought")
            st.session_state["active_preset"] = "Drought Stress"
        if pr4.button("Heatwave (+3.5°C)", use_container_width=True):
            st.session_state["weather_df"] = apply_weather_preset(season, "heatwave")
            st.session_state["active_preset"] = "Heatwave"
        if pr5.button("Monsoon (+45%)", use_container_width=True):
            st.session_state["weather_df"] = apply_weather_preset(season, "monsoon")
            st.session_state["active_preset"] = "Excess Monsoon"

        st.caption(f"Active Weather Source: **{st.session_state.get('active_preset', 'Normal Season')}**")

        w_left, w_right = st.columns([1.35, 1], gap="medium")
        with w_left:
            edited_weather = st.data_editor(st.session_state["weather_df"], hide_index=True, disabled=["Month"], use_container_width=True)
            tot_rain = float(edited_weather["Rainfall"].sum())
            avg_temp = float(edited_weather["Temperature"].mean())
            max_temp = float(edited_weather["Temperature"].max())
            tot_gdd = float(((edited_weather["Temperature"] - 10.0).clip(lower=0) * 30.0).sum())
            st.markdown(
                f"""
                <div class="weather-strip">
                    <div class="w-stat"><div class="w-stat-label">Total Rainfall</div><div class="w-stat-val">{tot_rain:,.0f} mm</div></div>
                    <div class="w-stat"><div class="w-stat-label">Mean Temp</div><div class="w-stat-val">{avg_temp:.1f} °C</div></div>
                    <div class="w-stat"><div class="w-stat-label">Peak Temp</div><div class="w-stat-val">{max_temp:.1f} °C</div></div>
                    <div class="w-stat"><div class="w-stat-label">Est. Season GDD</div><div class="w-stat-val">{tot_gdd:,.0f} °C·d</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with w_right:
            wfig = go.Figure()
            wfig.add_bar(x=edited_weather["Month"], y=edited_weather["Rainfall"], name="Rainfall (mm)", marker_color="#3B82F6", opacity=0.75)
            wfig.add_scatter(x=edited_weather["Month"], y=edited_weather["Temperature"], name="Temp (°C)", yaxis="y2", mode="lines+markers", line=dict(color="#F97316", width=3), marker=dict(size=7))
            wfig.update_layout(
                title="Seasonal Weather Profile", height=310, margin=dict(l=10, r=10, t=38, b=10),
                yaxis=dict(title="Rainfall (mm)"), yaxis2=dict(title="Temp (°C)", overlaying="y", side="right"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", template=T["plotly_tpl"],
            )
            st.plotly_chart(wfig, use_container_width=True)

        st.markdown("")
        if st.button("🚀 Run Pre-Harvest Yield Forecast", type="primary"):
            payload = {
                "State": state, "District": district, "Crop": crop, "Season": season,
                "Area": area, "Nitrogen": nitrogen, "Phosphorus": phosphorus, "Potassium": potassium,
                "Soil_Moisture": soil_moisture, "Soil_pH": soil_ph,
                "Prev_Year_Yield": prev_yield if prev_yield > 0 else None,
                "weather_sequence": edited_weather.drop(columns=["Month"]).to_dict(orient="records"),
            }
            with st.spinner("Running Multi-Input LSTM, XGBoost & SHAP explainability..."):
                try:
                    res = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
                    res.raise_for_status()
                    st.session_state["last_prediction"] = res.json()
                    st.session_state["last_advisories"] = build_agronomic_advisories(crop, edited_weather, nitrogen, soil_ph, soil_moisture)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    if "last_prediction" in st.session_state:
        pred = st.session_state["last_prediction"]
        bench = CROP_BENCHMARKS.get(pred["crop"], {"avg": 3.5, "max": 8.0})
        with st.container(border=True):
            st.markdown("#### Forecast Intelligence & Explainability")
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi("Multi-Input LSTM", f"{pred['lstm_yield']:.2f} t/ha", "Deep temporal forecast", "#10B981")
            with k2:
                render_kpi("XGBoost Benchmark", f"{pred['xgboost_yield']:.2f} t/ha", "Tabular ensemble reference", "#3B82F6")
            with k3:
                render_kpi("95% Confidence Band", f"{pred['confidence_low']:.2f} – {pred['confidence_high']:.2f}", "tonnes / hectare range", "#14B8A6")
            with k4:
                render_kpi("Model Agreement", f"{pred['confidence_score']:.1f}%", "LSTM vs. XGBoost alignment", "#F59E0B")

            st.markdown(
                f"""
                <div class="prod-banner">
                    <strong>Estimated Total Production:</strong>
                    {pred['estimated_total_production_tonnes']:,.2f} tonnes across {pred['area']:,.0f} hectares
                    of <strong>{pred['crop']}</strong> ({pred['season']}) in <strong>{pred['district']}, {pred['state']}</strong>.
                </div>
                """,
                unsafe_allow_html=True,
            )

            r_col1, r_col2, r_col3 = st.columns([1.45, 1, 1], gap="medium")
            with r_col1:
                drivers = pred.get("top_drivers", [])
                if drivers:
                    drv_df = pd.DataFrame(drivers).sort_values("shap_impact")
                    sfig = px.bar(
                        drv_df, x="shap_impact", y="feature", orientation="h", color="direction",
                        color_discrete_map={"increases yield": "#10B981", "decreases yield": "#F97316"},
                        title="Local SHAP Drivers (Why This Yield?)",
                        labels={"shap_impact": "Yield Impact (t/ha)", "feature": ""},
                        template=T["plotly_tpl"],
                    )
                    sfig.update_layout(height=310, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title="")
                    st.plotly_chart(sfig, use_container_width=True)
            with r_col2:
                ygauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta", value=pred["lstm_yield"],
                    delta={"reference": bench["avg"], "relative": True, "valueformat": ".1%"},
                    title={"text": f"vs. {pred['crop']} Avg ({bench['avg']} t/ha)", "font": {"size": 14, "color": T["text"]}},
                    number={"suffix": " t/ha", "font": {"size": 22, "color": T["text"]}},
                    gauge={
                        "axis": {"range": [0, max(bench["max"], pred["lstm_yield"] * 1.2)]},
                        "bar": {"color": "#10B981"},
                        "threshold": {"line": {"color": "#F97316", "width": 3}, "thickness": 0.75, "value": bench["avg"]},
                    },
                ))
                ygauge.update_layout(height=260, margin=dict(l=12, r=12, t=45, b=5), paper_bgcolor="rgba(0,0,0,0)", template=T["plotly_tpl"])
                st.plotly_chart(ygauge, use_container_width=True)
                try:
                    pdf_res = requests.get(f"{API_URL}/report/{pred['id']}", timeout=10)
                    if pdf_res.status_code == 200:
                        st.download_button("📄 Download PDF Report", data=pdf_res.content, file_name=f"crop_yield_report_{pred['id']}.pdf", mime="application/pdf", use_container_width=True)
                except Exception:
                    pass
            with r_col3:
                st.markdown("**Agronomic Action Advisories**")
                for tip in st.session_state.get("last_advisories", []):
                    st.markdown(f"<div class='advisory-box'>{tip}</div>", unsafe_allow_html=True)


# ================= PAGE 3: MODEL BENCHMARKS =================
elif page == "Benchmarks":
    with st.container(border=True):
        st.markdown("#### Test-Set Model Comparison (Chronological Split)")
        if live_metrics:
            mdf = pd.DataFrame.from_dict(live_metrics, orient="index").reset_index().rename(columns={"index": "Model"}).sort_values("RMSE")
            st.dataframe(mdf, hide_index=True, use_container_width=True)
            b1, b2 = st.columns(2)
            with b1:
                fig_rmse = px.bar(mdf, x="RMSE", y="Model", orientation="h", title="RMSE (Lower is Better)", color="Model", color_discrete_sequence=px.colors.qualitative.Set2, template=T["plotly_tpl"])
                fig_rmse.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_rmse, use_container_width=True)
            with b2:
                fig_r2 = px.bar(mdf, x="R2", y="Model", orientation="h", title="R² Score (Higher is Better)", color="Model", color_discrete_sequence=px.colors.qualitative.Set2, template=T["plotly_tpl"])
                fig_r2.update_layout(showlegend=False, xaxis_range=[max(0, mdf["R2"].min() - 0.03), 1.01], paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_r2, use_container_width=True)
        else:
            st.warning("Start the FastAPI backend to load live model benchmarks.")

    with st.container(border=True):
        st.markdown("#### Multi-Input LSTM Training & Residual Diagnostics")
        d1, d2 = st.columns(2)
        with d1:
            if (REPORTS_DIR / "loss_curve.png").exists():
                st.image(str(REPORTS_DIR / "loss_curve.png"))
            if (REPORTS_DIR / "residual_plot.png").exists():
                st.image(str(REPORTS_DIR / "residual_plot.png"))
        with d2:
            if (REPORTS_DIR / "predicted_vs_actual.png").exists():
                st.image(str(REPORTS_DIR / "predicted_vs_actual.png"))


# ================= PAGE 4: EXPLAINABLE AI LAB =================
elif page == "XAI":
    with st.container(border=True):
        st.markdown("#### Global Feature Importance & Temporal Weather Attribution")
        x1, x2 = st.columns(2)
        with x1:
            if (REPORTS_DIR / "shap_global_importance.png").exists():
                st.image(str(REPORTS_DIR / "shap_global_importance.png"), caption="Global Top Yield Drivers (TreeSHAP)")
        with x2:
            if (REPORTS_DIR / "lstm_temporal_importance.png").exists():
                st.image(str(REPORTS_DIR / "lstm_temporal_importance.png"), caption="Multi-Input LSTM Month-by-Month Sensitivity")


# ================= PAGE 5: PREDICTION HISTORY =================
elif page == "History":
    with st.container(border=True):
        st.markdown("#### Logged Forecasts & Trend Analytics")
        h_top1, _ = st.columns([1, 3])
        crop_filter = h_top1.selectbox("Filter by Crop", ["All", "Rice", "Wheat", "Maize", "Potato"])
        params = {"limit": 100} if crop_filter == "All" else {"limit": 100, "crop": crop_filter}

        try:
            hist = requests.get(f"{API_URL}/history", params=params, timeout=5).json().get("records", [])
            if hist:
                hdf = pd.DataFrame(hist).drop(columns=["top_drivers"], errors="ignore")
                hk1, hk2, hk3 = st.columns(3)
                with hk1:
                    render_kpi("Total Forecasts", f"{len(hdf)}", "Stored in database", "#10B981")
                with hk2:
                    render_kpi("Average LSTM Yield", f"{hdf['lstm_yield'].mean():.2f} t/ha", "Across filtered records", "#3B82F6")
                with hk3:
                    render_kpi("Avg Model Agreement", f"{hdf['confidence_score'].mean():.1f}%", "Cross-model consistency", "#F59E0B")
                st.markdown("")
                tfig = px.scatter(hdf, x="timestamp", y="lstm_yield", color="crop", size="area", hover_data=["district", "season", "xgboost_yield"], title="Logged Forecast Timeline", template=T["plotly_tpl"])
                tfig.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(tfig, use_container_width=True)
                st.dataframe(hdf, hide_index=True, use_container_width=True)
                st.download_button("📥 Export History (CSV)", data=hdf.to_csv(index=False).encode("utf-8"), file_name="prediction_history.csv", mime="text/csv")
            else:
                st.info("No predictions logged yet. Run a forecast in the Forecast page.")
        except Exception:
            st.warning("Start the FastAPI backend to view prediction history.")


# ================= PAGE 6: BATCH CSV SCORING =================
elif page == "Batch":
    with st.container(border=True):
        st.markdown("#### Batch Field Prediction via CSV Upload")
        template_df = pd.DataFrame([
            {"State": "West Bengal", "District": "Purba Medinipur", "Crop": "Rice", "Season": "Kharif", "Area": 12000, "Nitrogen": 85, "Phosphorus": 48, "Potassium": 55, "Soil_Moisture": 38, "Soil_pH": 6.5},
            {"State": "Punjab", "District": "Ludhiana", "Crop": "Wheat", "Season": "Rabi", "Area": 18500, "Nitrogen": 95, "Phosphorus": 52, "Potassium": 60, "Soil_Moisture": 34, "Soil_pH": 6.8},
            {"State": "West Bengal", "District": "Bardhaman", "Crop": "Potato", "Season": "Rabi", "Area": 6500, "Nitrogen": 90, "Phosphorus": 58, "Potassium": 72, "Soil_Moisture": 42, "Soil_pH": 6.2},
        ])
        st.download_button("⬇️ Download Sample CSV Template", data=template_df.to_csv(index=False).encode("utf-8"), file_name="batch_crop_template.csv", mime="text/csv")
        uploaded = st.file_uploader("Upload Field CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            st.dataframe(batch_df, hide_index=True, use_container_width=True)
            if st.button("🚀 Run Batch Forecast", type="primary"):
                scored_rows = []
                prog = st.progress(0)
                for idx, row in batch_df.iterrows():
                    s_name = row["Season"] if row["Season"] in DEFAULT_WEATHER else "Kharif"
                    w_seq = [{k: v for k, v in m.items() if k != "Month"} for m in DEFAULT_WEATHER[s_name]]
                    payload = {
                        "State": str(row["State"]), "District": str(row["District"]), "Crop": str(row["Crop"]), "Season": str(s_name),
                        "Area": float(row["Area"]), "Nitrogen": float(row["Nitrogen"]), "Phosphorus": float(row["Phosphorus"]),
                        "Potassium": float(row["Potassium"]), "Soil_Moisture": float(row["Soil_Moisture"]), "Soil_pH": float(row["Soil_pH"]),
                        "weather_sequence": w_seq,
                    }
                    r = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
                    if r.status_code == 200:
                        out = r.json()
                        scored_rows.append({
                            **row.to_dict(),
                            "LSTM_Yield_t_ha": out["lstm_yield"],
                            "XGBoost_Yield_t_ha": out["xgboost_yield"],
                            "Est_Production_Tonnes": out["estimated_total_production_tonnes"],
                            "Agreement_Pct": out["confidence_score"],
                        })
                    prog.progress((idx + 1) / len(batch_df))
                if scored_rows:
                    res_df = pd.DataFrame(scored_rows)
                    st.success(f"Scored {len(res_df)} fields successfully.")
                    st.dataframe(res_df, hide_index=True, use_container_width=True)
                    st.download_button("📥 Download Scored CSV", data=res_df.to_csv(index=False).encode("utf-8"), file_name="scored_crop_yields.csv", mime="text/csv")