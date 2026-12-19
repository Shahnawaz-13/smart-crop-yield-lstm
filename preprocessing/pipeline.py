from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from configs.config import (
    BASE_TEMP_GDD,
    CATEGORICAL_COLS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    PREPROCESSOR_PATH,
    SEASON_MONTHS,
    SEQUENCE_LENGTH,
    SOIL_AND_AGRI_COLS,
    TARGET_COL,
    TRAIN_END_YEAR,
    VAL_END_YEAR,
    WEATHER_SEQ_COLS,
)

ENGINEERED_SEQ_COLS = WEATHER_SEQ_COLS + [
    "GDD",
    "Cumulative_Rainfall",
    "Temp_Rolling_Mean",
    "Rain_Lag_1",
]

TABULAR_WEATHER_COLS = [
    "Season_Total_Rainfall",
    "Season_Mean_Temp",
    "Season_Max_Temp",
    "Season_Mean_Humidity",
    "Season_Total_GDD",
    "Season_Mean_Solar",
]


def engineer_weather_sequence(seq_df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, float]]:
    """Add temporal agronomic features to a 6-step growing-season weather DataFrame."""
    df = seq_df[WEATHER_SEQ_COLS].copy().reset_index(drop=True)
    df[WEATHER_SEQ_COLS] = df[WEATHER_SEQ_COLS].interpolate(limit_direction="both")

    df["GDD"] = np.maximum(0.0, df["Temperature"] - BASE_TEMP_GDD) * 30.0
    df["Cumulative_Rainfall"] = df["Rainfall"].cumsum()
    df["Temp_Rolling_Mean"] = df["Temperature"].rolling(window=2, min_periods=1).mean()
    df["Rain_Lag_1"] = df["Rainfall"].shift(1).fillna(0.0)

    summary = {
        "Season_Total_Rainfall": float(df["Rainfall"].sum()),
        "Season_Mean_Temp": float(df["Temperature"].mean()),
        "Season_Max_Temp": float(df["Temperature"].max()),
        "Season_Mean_Humidity": float(df["Humidity"].mean()),
        "Season_Total_GDD": float(df["GDD"].sum()),
        "Season_Mean_Solar": float(df["Solar_Radiation"].mean()),
    }
    return df[ENGINEERED_SEQ_COLS].to_numpy(dtype=np.float32), summary


def build_aligned_dataset(
    crop_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Align each crop-season record with its 6-month growing-season weather sequence."""
    crop_df = crop_df.sort_values(["District", "Crop", "Year"]).reset_index(drop=True)
    crop_df["Prev_Year_Yield"] = crop_df.groupby(["District", "Crop"])[TARGET_COL].shift(1)

    valid_rows = []
    sequences = []

    for _, row in crop_df.iterrows():
        season = row["Season"]
        year = int(row["Year"])
        district = row["District"]
        months = SEASON_MONTHS.get(season, [6, 7, 8, 9, 10, 11])

        if season == "Rabi":
            w_part1 = weather_df[
                (weather_df["District"] == district)
                & (weather_df["Year"] == year)
                & (weather_df["Month"].isin([11, 12]))
            ].sort_values("Month")
            w_part2 = weather_df[
                (weather_df["District"] == district)
                & (weather_df["Year"] == year + 1)
                & (weather_df["Month"].isin([1, 2, 3, 4]))
            ].sort_values("Month")
            w_slice = pd.concat([w_part1, w_part2], ignore_index=True)
        else:
            w_slice = weather_df[
                (weather_df["District"] == district)
                & (weather_df["Year"] == year)
                & (weather_df["Month"].isin(months))
            ].sort_values("Month")

        if len(w_slice) != SEQUENCE_LENGTH:
            continue

        seq_arr, weather_summary = engineer_weather_sequence(w_slice)
        row_dict = row.to_dict()
        row_dict.update(weather_summary)
        valid_rows.append(row_dict)
        sequences.append(seq_arr)

    aligned_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    X_seq = np.stack(sequences, axis=0)  # (N, SEQUENCE_LENGTH, len(ENGINEERED_SEQ_COLS))
    return aligned_df, X_seq


class CropYieldPreprocessor:
    """Leak-free preprocessor for static features, tabular baseline features, and 3D sequences."""

    def __init__(self) -> None:
        self.static_num_cols = SOIL_AND_AGRI_COLS + ["Prev_Year_Yield"]
        self.tab_num_cols = self.static_num_cols + TABULAR_WEATHER_COLS
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.static_scaler = StandardScaler()
        self.tab_scaler = StandardScaler()
        self.seq_scaler = MinMaxScaler()
        self.medians_: Dict[str, float] = {}
        self.iqr_bounds_: Dict[str, Tuple[float, float]] = {}
        self.crop_yield_medians_: Dict[str, float] = {}
        self.global_yield_median_: float = 3.5
        self.static_feature_names_: List[str] = []
        self.tab_feature_names_: List[str] = []

    def _impute_and_clip(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        out = df[cols].copy()
        for col in cols:
            if col == "Prev_Year_Yield":
                fallback = df["Crop"].map(self.crop_yield_medians_).fillna(self.global_yield_median_)
                out[col] = out[col].fillna(fallback)
            else:
                out[col] = out[col].fillna(self.medians_[col])
            low, high = self.iqr_bounds_[col]
            out[col] = out[col].clip(lower=low, upper=high)
        return out

    def fit(self, df_train: pd.DataFrame, X_seq_train: np.ndarray) -> "CropYieldPreprocessor":
        self.crop_yield_medians_ = df_train.groupby("Crop")[TARGET_COL].median().to_dict()
        self.global_yield_median_ = float(df_train[TARGET_COL].median())

        for col in self.tab_num_cols:
            series = df_train[col].dropna()
            self.medians_[col] = float(series.median())
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            self.iqr_bounds_[col] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))

        cat_encoded = self.ohe.fit_transform(df_train[CATEGORICAL_COLS])
        cat_names = list(self.ohe.get_feature_names_out(CATEGORICAL_COLS))

        static_clean = self._impute_and_clip(df_train, self.static_num_cols)
        self.static_scaler.fit(static_clean)
        self.static_feature_names_ = cat_names + self.static_num_cols

        tab_clean = self._impute_and_clip(df_train, self.tab_num_cols)
        self.tab_scaler.fit(tab_clean)
        self.tab_feature_names_ = cat_names + self.tab_num_cols

        n_samples, seq_len, n_feat = X_seq_train.shape
        self.seq_scaler.fit(X_seq_train.reshape(n_samples * seq_len, n_feat))
        return self

    def transform(
        self, df: pd.DataFrame, X_seq: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cat_encoded = self.ohe.transform(df[CATEGORICAL_COLS])

        static_clean = self._impute_and_clip(df, self.static_num_cols)
        static_scaled = self.static_scaler.transform(static_clean)
        X_static = np.hstack([cat_encoded, static_scaled]).astype(np.float32)

        tab_clean = self._impute_and_clip(df, self.tab_num_cols)
        tab_scaled = self.tab_scaler.transform(tab_clean)
        X_tab = np.hstack([cat_encoded, tab_scaled]).astype(np.float32)

        n_samples, seq_len, n_feat = X_seq.shape
        X_seq_scaled = self.seq_scaler.transform(
            X_seq.reshape(n_samples * seq_len, n_feat)
        ).reshape(n_samples, seq_len, n_feat).astype(np.float32)

        return X_seq_scaled, X_static, X_tab

    def transform_single(
        self, static_input: Dict, weather_sequence: List[Dict]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform a single FastAPI prediction request into model-ready tensors."""
        seq_df = pd.DataFrame(weather_sequence)
        seq_arr, weather_summary = engineer_weather_sequence(seq_df)
        row = dict(static_input)
        row.setdefault("Prev_Year_Yield", np.nan)
        row.update(weather_summary)

        single_df = pd.DataFrame([row])
        return self.transform(single_df, seq_arr[np.newaxis, :, :])


def run_preprocessing() -> None:
    crop_df = pd.read_csv(DATA_RAW_DIR / "crop_soil_data.csv")
    weather_df = pd.read_csv(DATA_RAW_DIR / "weather_monthly.csv")

    aligned_df, X_seq = build_aligned_dataset(crop_df, weather_df)
    aligned_df.to_csv(DATA_PROCESSED_DIR / "aligned_crop_weather.csv", index=False)

    train_mask = aligned_df["Year"] <= TRAIN_END_YEAR
    val_mask = (aligned_df["Year"] > TRAIN_END_YEAR) & (aligned_df["Year"] <= VAL_END_YEAR)
    test_mask = aligned_df["Year"] > VAL_END_YEAR

    df_train, df_val, df_test = aligned_df[train_mask], aligned_df[val_mask], aligned_df[test_mask]
    seq_train, seq_val, seq_test = X_seq[train_mask], X_seq[val_mask], X_seq[test_mask]

    CropYieldPreprocessor.__module__ = "preprocessing.pipeline"
    preprocessor = CropYieldPreprocessor().fit(df_train, seq_train)
    X_seq_train, X_static_train, X_tab_train = preprocessor.transform(df_train, seq_train)
    X_seq_val, X_static_val, X_tab_val = preprocessor.transform(df_val, seq_val)
    X_seq_test, X_static_test, X_tab_test = preprocessor.transform(df_test, seq_test)

    y_train = df_train[TARGET_COL].to_numpy(dtype=np.float32)
    y_val = df_val[TARGET_COL].to_numpy(dtype=np.float32)
    y_test = df_test[TARGET_COL].to_numpy(dtype=np.float32)

    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    np.savez(
        DATA_PROCESSED_DIR / "processed_data.npz",
        X_seq_train=X_seq_train, X_static_train=X_static_train, X_tab_train=X_tab_train, y_train=y_train,
        X_seq_val=X_seq_val,     X_static_val=X_static_val,     X_tab_val=X_tab_val,     y_val=y_val,
        X_seq_test=X_seq_test,   X_static_test=X_static_test,   X_tab_test=X_tab_test,   y_test=y_test,
    )

    print(f"Saved preprocessor -> {PREPROCESSOR_PATH}")
    print(f"Train samples: {len(y_train)} | Val samples: {len(y_val)} | Test samples: {len(y_test)}")
    print(f"LSTM Weather Sequence Shape: {X_seq_train.shape}")
    print(f"LSTM Static Feature Shape:   {X_static_train.shape}")
    print(f"Baseline Tabular Shape:      {X_tab_train.shape}")


if __name__ == "__main__":
    from preprocessing.pipeline import run_preprocessing as _run
    _run()