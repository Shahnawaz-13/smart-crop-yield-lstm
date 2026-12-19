import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import requests

from configs.config import (
    DATA_RAW_DIR,
    DISTRICT_COORDS,
    SEASON_MONTHS,
    WEATHER_SEQ_COLS,
)

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"

DISTRICT_STATE_MAP = {
    "Purba Medinipur": "West Bengal",
    "Bardhaman": "West Bengal",
    "Ludhiana": "Punjab",
    "Karnal": "Haryana",
    "Nashik": "Maharashtra",
}

CROP_PROFILES = {
    "Rice":  {"season": "Kharif", "base_yield": 3.4, "opt_temp": 27.0, "opt_rain": 1100.0},
    "Wheat": {"season": "Rabi",   "base_yield": 4.2, "opt_temp": 18.0, "opt_rain": 220.0},
    "Maize": {"season": "Kharif", "base_yield": 3.1, "opt_temp": 25.0, "opt_rain": 650.0},
    "Potato": {"season": "Rabi",  "base_yield": 21.0, "opt_temp": 17.5, "opt_rain": 180.0},
}


def fetch_nasa_power_monthly(
    district: str,
    lat: float,
    lon: float,
    start_year: int = 2005,
    end_year: int = 2023,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch monthly agroclimatology weather data from NASA POWER API."""
    params = {
        "parameters": "T2M,PRECTOTCORR,RH2M,WS2M,PS,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start_year,
        "end": end_year,
        "format": "JSON",
    }
    response = requests.get(NASA_POWER_URL, params=params, timeout=timeout)
    response.raise_for_status()
    param_data = response.json()["properties"]["parameter"]

    rows = []
    for ym_key in sorted(param_data["T2M"].keys()):
        year = int(ym_key[:4])
        month = int(ym_key[4:6])
        if month == 13:  # NASA POWER includes month 13 as annual average
            continue

        def _clean(name: str) -> float:
            val = param_data[name].get(ym_key, -999.0)
            return np.nan if val <= -900 else float(val)

        solar = _clean("ALLSKY_SFC_SW_DWN")
        rain_mm_day = _clean("PRECTOTCORR")
        sunshine = np.clip((solar / 25.0) * 11.5, 2.5, 12.5) if not np.isnan(solar) else np.nan

        rows.append({
            "District": district,
            "Year": year,
            "Month": month,
            "Temperature": _clean("T2M"),
            "Rainfall": rain_mm_day * 30.4 if not np.isnan(rain_mm_day) else np.nan,
            "Humidity": _clean("RH2M"),
            "Wind_Speed": _clean("WS2M"),
            "Pressure": _clean("PS"),
            "Solar_Radiation": solar,
            "Sunshine_Hours": sunshine,
        })

    df = pd.DataFrame(rows)
    df[WEATHER_SEQ_COLS] = df[WEATHER_SEQ_COLS].interpolate(limit_direction="both")
    return df


def fetch_all_districts_weather(
    start_year: int = 2005,
    end_year: int = 2023,
    district_coords: Dict[str, Tuple[float, float]] = DISTRICT_COORDS,
) -> pd.DataFrame:
    """Download and combine monthly weather for all configured districts."""
    frames = []
    for district, (lat, lon) in district_coords.items():
        print(f"Fetching NASA POWER weather for {district} ({lat}, {lon})...")
        frames.append(fetch_nasa_power_monthly(district, lat, lon, start_year, end_year))
    weather_df = pd.concat(frames, ignore_index=True)
    out_path = DATA_RAW_DIR / "weather_monthly.csv"
    weather_df.to_csv(out_path, index=False)
    print(f"Saved weather dataset -> {out_path} ({len(weather_df)} rows)")
    return weather_df


def load_crop_csv(csv_path: Path) -> pd.DataFrame:
    """Load a Kaggle / Data.gov.in crop CSV and normalize columns without target leakage."""
    df = pd.read_csv(csv_path)
    rename_map = {
        "State_Name": "State",
        "District_Name": "District",
        "Crop_Year": "Year",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    for col in ("State", "District", "Crop", "Season"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    if "Yield" not in df.columns and {"Production", "Area"}.issubset(df.columns):
        df = df[df["Area"] > 0].copy()
        df["Yield"] = df["Production"] / df["Area"]

    # Always drop Production so it can never leak into model features
    if "Production" in df.columns:
        df = df.drop(columns=["Production"])

    return df.dropna(subset=["Yield"]).reset_index(drop=True)


def generate_sample_dataset(
    start_year: int = 2005,
    end_year: int = 2023,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic starter weather + crop/soil CSVs for immediate end-to-end testing."""
    rng = np.random.default_rng(seed)

    # 1. Monthly weather across districts (2005-2023)
    weather_rows = []
    for district, (lat, _) in DISTRICT_COORDS.items():
        lat_offset = (lat - 22.0) * -0.25  # Slightly cooler further north
        for year in range(start_year, end_year + 1):
            year_rain_factor = rng.normal(1.0, 0.14)
            year_temp_shift = (year - start_year) * 0.03 + rng.normal(0.0, 0.6)
            for month in range(1, 13):
                # Seasonal cycle for India: hot pre-monsoon, wet Jun-Sep, cool Dec-Jan
                temp = (
                    25.5
                    + 7.5 * np.sin((month - 2.5) * np.pi / 6.0)
                    + lat_offset
                    + year_temp_shift
                    + rng.normal(0.0, 0.9)
                )
                is_monsoon = month in (6, 7, 8, 9)
                base_rain = rng.uniform(160, 320) if is_monsoon else rng.uniform(10, 55)
                rain = max(0.0, base_rain * year_rain_factor + rng.normal(0.0, 18.0))
                humidity = np.clip(52 + (28 if is_monsoon else 0) + rng.normal(0, 6), 25, 96)
                wind = np.clip(2.2 + (1.1 if is_monsoon else 0) + rng.normal(0, 0.4), 0.5, 8.0)
                pressure = np.clip(100.8 - (0.6 if is_monsoon else 0) + rng.normal(0, 0.25), 98.5, 102.5)
                solar = np.clip(19.0 - (4.5 if is_monsoon else 0) + rng.normal(0, 1.4), 8.0, 26.0)
                sunshine = np.clip((solar / 25.0) * 11.5 + rng.normal(0, 0.4), 2.5, 12.5)

                weather_rows.append({
                    "District": district,
                    "Year": year,
                    "Month": month,
                    "Temperature": round(float(temp), 2),
                    "Rainfall": round(float(rain), 2),
                    "Humidity": round(float(humidity), 2),
                    "Wind_Speed": round(float(wind), 2),
                    "Pressure": round(float(pressure), 2),
                    "Solar_Radiation": round(float(solar), 2),
                    "Sunshine_Hours": round(float(sunshine), 2),
                })

    weather_df = pd.DataFrame(weather_rows)

    # 2. Crop + soil records linked directly to growing-season weather
    crop_rows = []
    for district in DISTRICT_COORDS:
        state = DISTRICT_STATE_MAP[district]
        district_fertility = rng.uniform(0.92, 1.12)
        for year in range(start_year, end_year + 1):
            for crop, prof in CROP_PROFILES.items():
                season = prof["season"]
                months = SEASON_MONTHS[season]

                # Handle Rabi crossing calendar years (Nov-Dec of year, Jan-Apr of year+1)
                if season == "Rabi":
                    w_slice = weather_df[
                        (weather_df["District"] == district)
                        & (
                            ((weather_df["Year"] == year) & (weather_df["Month"].isin([11, 12])))
                            | ((weather_df["Year"] == year + 1) & (weather_df["Month"].isin([1, 2, 3, 4])))
                        )
                    ]
                    if len(w_slice) < len(months):
                        continue
                else:
                    w_slice = weather_df[
                        (weather_df["District"] == district)
                        & (weather_df["Year"] == year)
                        & (weather_df["Month"].isin(months))
                    ]

                mean_temp = w_slice["Temperature"].mean()
                total_rain = w_slice["Rainfall"].sum()

                nitrogen = rng.uniform(45, 125)
                phosphorus = rng.uniform(25, 75)
                potassium = rng.uniform(30, 90)
                soil_moisture = np.clip(22 + 0.015 * total_rain + rng.normal(0, 3), 12, 65)
                soil_ph = np.clip(rng.normal(6.6, 0.55), 5.0, 8.5)
                area = rng.uniform(1500, 45000)

                # Agronomic response curve: temp optimality, rainfall optimality, NPK & pH
                temp_penalty = np.exp(-0.5 * ((mean_temp - prof["opt_temp"]) / 6.0) ** 2)
                rain_penalty = np.exp(-0.5 * ((total_rain - prof["opt_rain"]) / (0.45 * prof["opt_rain"])) ** 2)
                npk_boost = 0.85 + 0.25 * ((nitrogen / 125 + phosphorus / 75 + potassium / 90) / 3.0)
                ph_factor = 1.0 - 0.08 * abs(soil_ph - 6.7)
                tech_trend = 1.0 + 0.008 * (year - start_year)

                yield_val = (
                    prof["base_yield"]
                    * district_fertility
                    * (0.55 + 0.45 * temp_penalty)
                    * (0.55 + 0.45 * rain_penalty)
                    * npk_boost
                    * ph_factor
                    * tech_trend
                    + rng.normal(0, prof["base_yield"] * 0.04)
                )

                crop_rows.append({
                    "Year": year,
                    "State": state,
                    "District": district,
                    "Crop": crop,
                    "Season": season,
                    "Area": round(float(area), 1),
                    "Nitrogen": round(float(nitrogen), 2),
                    "Phosphorus": round(float(phosphorus), 2),
                    "Potassium": round(float(potassium), 2),
                    "Soil_Moisture": round(float(soil_moisture), 2),
                    "Soil_pH": round(float(soil_ph), 2),
                    "Yield": round(max(0.3, float(yield_val)), 3),
                })

    crop_df = pd.DataFrame(crop_rows)

    weather_path = DATA_RAW_DIR / "weather_monthly.csv"
    crop_path = DATA_RAW_DIR / "crop_soil_data.csv"
    weather_df.to_csv(weather_path, index=False)
    crop_df.to_csv(crop_path, index=False)

    print(f"Saved weather data -> {weather_path} ({len(weather_df)} rows)")
    print(f"Saved crop/soil data -> {crop_path} ({len(crop_df)} rows)")
    return crop_df, weather_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load or generate crop & weather datasets.")
    parser.add_argument(
        "--fetch-nasa",
        action="store_true",
        help="Fetch real monthly weather from NASA POWER API instead of synthetic weather.",
    )
    args = parser.parse_args()

    if args.fetch_nasa:
        fetch_all_districts_weather()
    else:
        generate_sample_dataset()