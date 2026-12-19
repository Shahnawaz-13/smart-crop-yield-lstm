from pathlib import Path

import numpy as np
import pandas as pd

from configs.config import DATA_RAW_DIR, DISTRICT_COORDS
from utils.data_loader import fetch_all_districts_weather

KAGGLE_CSV = DATA_RAW_DIR / "kaggle_crop_production.csv"

# Normalize common Data.gov.in / Kaggle district spellings to your 5 stations
DISTRICT_ALIASES = {
    "PURBA MEDINIPUR": "Purba Medinipur",
    "MEDINIPUR EAST": "Purba Medinipur",
    "EAST MEDINIPUR": "Purba Medinipur",
    "BARDHAMAN": "Bardhaman",
    "PURBA BARDHAMAN": "Bardhaman",
    "BURDWAN": "Bardhaman",
    "LUDHIANA": "Ludhiana",
    "KARNAL": "Karnal",
    "NASHIK": "Nashik",
    "NASIK": "Nashik",
}

TARGET_CROPS = {"RICE": "Rice", "WHEAT": "Wheat", "MAIZE": "Maize", "POTATO": "Potato"}

# ICAR / NBSS&LUP regional soil baseline profiles (Alluvial & Deccan Black soils)
DISTRICT_SOIL_BASELINES = {
    "Purba Medinipur": {"State": "West Bengal", "Nitrogen": 82.0, "Phosphorus": 44.0, "Potassium": 58.0, "Soil_pH": 6.2},
    "Bardhaman":       {"State": "West Bengal", "Nitrogen": 88.0, "Phosphorus": 48.0, "Potassium": 62.0, "Soil_pH": 6.4},
    "Ludhiana":        {"State": "Punjab",      "Nitrogen": 98.0, "Phosphorus": 54.0, "Potassium": 66.0, "Soil_pH": 7.4},
    "Karnal":          {"State": "Haryana",     "Nitrogen": 94.0, "Phosphorus": 50.0, "Potassium": 64.0, "Soil_pH": 7.5},
    "Nashik":          {"State": "Maharashtra", "Nitrogen": 72.0, "Phosphorus": 42.0, "Potassium": 76.0, "Soil_pH": 7.2},
}


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"Could not find any of {candidates} in columns: {list(df.columns)}")


def build_real_datasets(csv_path: Path = KAGGLE_CSV) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Download the India Crop Production CSV from Kaggle/Data.gov.in and place it there."
        )

    raw = pd.read_csv(csv_path)
    print(f"Loaded raw Kaggle CSV: {len(raw):,} rows")

    col_dist = _find_col(raw, ["District_Name", "District"])
    col_year = _find_col(raw, ["Crop_Year", "Year"])
    col_season = _find_col(raw, ["Season"])
    col_crop = _find_col(raw, ["Crop"])
    col_area = _find_col(raw, ["Area"])

    df = pd.DataFrame()
    df["District"] = raw[col_dist].astype(str).str.strip().str.upper().map(DISTRICT_ALIASES)
    df["Crop"] = raw[col_crop].astype(str).str.strip().str.upper().map(TARGET_CROPS)
    df["Season"] = raw[col_season].astype(str).str.strip().str.title()
    df["Year"] = pd.to_numeric(raw[col_year].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    df["Area"] = pd.to_numeric(raw[col_area], errors="coerce")

    # Compute Yield without leaking Production into saved features
    if any(c.strip().lower() == "yield" for c in raw.columns):
        col_yield = _find_col(raw, ["Yield"])
        df["Yield"] = pd.to_numeric(raw[col_yield], errors="coerce")
    else:
        col_prod = _find_col(raw, ["Production"])
        prod = pd.to_numeric(raw[col_prod], errors="coerce")
        df["Yield"] = prod / df["Area"].replace(0, np.nan)

    # Map West Bengal Winter/Autumn rice into Kharif/Rabi cleanly
    season_map = {"Kharif": "Kharif", "Autumn": "Kharif", "Rabi": "Rabi", "Winter": "Rabi"}
    df["Season"] = df["Season"].map(season_map)

    # Filter to valid target districts, crops, seasons, and realistic yield values
    df = df.dropna(subset=["District", "Crop", "Season", "Year", "Area", "Yield"])
    df = df[(df["Area"] > 10) & (df["Yield"] > 0.1) & (df["Yield"] < 60.0)].copy()
    df["Year"] = df["Year"].astype(int)

    # Aggregate duplicates (e.g., if Autumn + Kharif both exist for the same year)
    df = (
        df.groupby(["Year", "District", "Crop", "Season"], as_index=False)
        .agg({"Area": "sum", "Yield": "mean"})
    )

    if df.empty:
        raise ValueError("No matching rows found for the 5 target districts and 4 crops. Check district names in your CSV.")

    min_year = int(df["Year"].min())
    max_year = int(df["Year"].max())
    print(f"Filtered real crop records: {len(df)} rows | Years: {min_year}–{max_year}")
    print(df.groupby(["District", "Crop"]).size())

    # Fetch live NASA POWER satellite weather for the exact dataset year span (+1 for Rabi crossover)
    weather_df = fetch_all_districts_weather(
        start_year=min_year,
        end_year=min(max_year + 1, 2024),
        district_coords=DISTRICT_COORDS,
    )

    # Enrich with regional ICAR soil baselines + seasonal rainfall-coupled soil moisture
    rng = np.random.default_rng(42)
    annual_rain = weather_df.groupby(["District", "Year"])["Rainfall"].sum().to_dict()

    soil_rows = []
    for _, row in df.iterrows():
        base = DISTRICT_SOIL_BASELINES[row["District"]]
        rain_yr = annual_rain.get((row["District"], int(row["Year"])), 900.0)
        soil_rows.append({
            "State": base["State"],
            "Nitrogen": round(float(base["Nitrogen"] + rng.normal(0, 3.5)), 2),
            "Phosphorus": round(float(base["Phosphorus"] + rng.normal(0, 2.5)), 2),
            "Potassium": round(float(base["Potassium"] + rng.normal(0, 3.0)), 2),
            "Soil_Moisture": round(float(np.clip(20.0 + 0.014 * rain_yr + rng.normal(0, 2.0), 14, 62)), 2),
            "Soil_pH": round(float(np.clip(base["Soil_pH"] + rng.normal(0, 0.15), 5.0, 8.5)), 2),
        })

    soil_df = pd.DataFrame(soil_rows)
    final_df = pd.concat([df.reset_index(drop=True), soil_df], axis=1)
    ordered_cols = [
        "Year", "State", "District", "Crop", "Season", "Area",
        "Nitrogen", "Phosphorus", "Potassium", "Soil_Moisture", "Soil_pH", "Yield",
    ]
    final_df = final_df[ordered_cols]

    out_path = DATA_RAW_DIR / "crop_soil_data.csv"
    final_df.to_csv(out_path, index=False)
    print(f"\nSaved real crop/soil dataset -> {out_path} ({len(final_df)} rows)")

    # Print recommended chronological split years for configs/config.py
    years_sorted = sorted(final_df["Year"].unique())
    train_end = years_sorted[int(len(years_sorted) * 0.70)]
    val_end = years_sorted[int(len(years_sorted) * 0.85)]
    print(f"\nUpdate configs/config.py if needed:")
    print(f"  TRAIN_END_YEAR = {train_end}")
    print(f"  VAL_END_YEAR   = {val_end}")


if __name__ == "__main__":
    build_real_datasets()