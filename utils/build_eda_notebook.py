import json
from pathlib import Path

from configs.config import BASE_DIR


def _md(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in lines]}


def _code(lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines],
    }


def build_notebook() -> None:
    cells = [
        _md([
            "# Exploratory Data Analysis (EDA) — Smart Crop Yield Prediction",
            "",
            "**Data Sources:**",
            "- **Agricultural Yield (1997–2019):** Ministry of Agriculture / Data.gov.in (Kaggle India Agriculture Crop Production)",
            "- **Climate Sequences:** NASA POWER Agroclimatology Monthly API (Temperature, Rainfall, Humidity, Wind, Pressure, Solar Radiation)",
            "- **Soil Profiles:** ICAR / NBSS&LUP regional soil baselines (NPK, pH, Moisture)",
        ]),
        _code([
            "from pathlib import Path",
            "import numpy as np",
            "import pandas as pd",
            "import matplotlib.pyplot as plt",
            "import plotly.express as px",
            "",
            "BASE_DIR = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()",
            "df = pd.read_csv(BASE_DIR / 'dataset' / 'processed' / 'aligned_crop_weather.csv')",
            "weather_df = pd.read_csv(BASE_DIR / 'dataset' / 'raw' / 'weather_monthly.csv')",
            "",
            "print(f'Aligned Crop-Weather Shape: {df.shape}')",
            "print(f'NASA POWER Monthly Weather Shape: {weather_df.shape}')",
            "print(f'Year Span: {df[\"Year\"].min()} – {df[\"Year\"].max()}')",
            "print('\\nMissing values per column:')",
            "print(df.isna().sum()[df.isna().sum() > 0])",
            "df.head()",
        ]),
        _md(["## 1. Statistical Summary by Crop"]),
        _code([
            "summary = df.groupby(['Crop', 'Season'])['Yield'].agg(['count', 'mean', 'std', 'min', 'median', 'max']).round(3)",
            "display(summary)",
            "",
            "fig, ax = plt.subplots(figsize=(9, 4.8))",
            "crops = sorted(df['Crop'].unique())",
            "ax.boxplot([df[df['Crop'] == c]['Yield'] for c in crops], tick_labels=crops, patch_artist=True)",
            "ax.set_title('Crop Yield Distribution (1997–2019 Real Data)')",
            "ax.set_ylabel('Yield (tonnes / hectare)')",
            "ax.grid(axis='y', alpha=0.3)",
            "plt.tight_layout()",
            "plt.savefig(BASE_DIR / 'reports' / 'eda_yield_distribution.png', dpi=180)",
            "plt.show()",
        ]),
        _md(["## 2. Multi-Year Yield Trends Across Districts (1997–2019)"]),
        _code([
            "trend = df.groupby(['Year', 'Crop'], as_index=False)['Yield'].mean()",
            "fig = px.line(",
            "    trend, x='Year', y='Yield', color='Crop', markers=True,",
            "    title='Average Crop Yield Trend Over Time (1997–2019)',",
            "    labels={'Yield': 'Mean Yield (tonnes/ha)'},",
            ")",
            "fig.show()",
        ]),
        _md(["## 3. NASA POWER Climate Seasonality (Rainfall & Temperature)"]),
        _code([
            "clim = weather_df.groupby(['District', 'Month'], as_index=False)[['Rainfall', 'Temperature']].mean()",
            "",
            "fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))",
            "for dist, grp in clim.groupby('District'):",
            "    axes[0].plot(grp['Month'], grp['Rainfall'], marker='o', label=dist)",
            "    axes[1].plot(grp['Month'], grp['Temperature'], marker='o', label=dist)",
            "",
            "axes[0].set_title('Mean Monthly Rainfall by District (NASA POWER)')",
            "axes[0].set_xlabel('Month')",
            "axes[0].set_ylabel('Rainfall (mm)')",
            "axes[0].set_xticks(range(1, 13))",
            "axes[0].grid(alpha=0.3)",
            "axes[0].legend(fontsize=8)",
            "",
            "axes[1].set_title('Mean Monthly Temperature by District (NASA POWER)')",
            "axes[1].set_xlabel('Month')",
            "axes[1].set_ylabel('Temperature (°C)')",
            "axes[1].set_xticks(range(1, 13))",
            "axes[1].grid(alpha=0.3)",
            "axes[1].legend(fontsize=8)",
            "",
            "plt.tight_layout()",
            "plt.savefig(BASE_DIR / 'reports' / 'eda_weather_seasonality.png', dpi=180)",
            "plt.show()",
        ]),
        _md(["## 4. Feature Correlation Heatmap"]),
        _code([
            "num_cols = [",
            "    'Yield', 'Area', 'Nitrogen', 'Phosphorus', 'Potassium',",
            "    'Soil_Moisture', 'Soil_pH', 'Prev_Year_Yield',",
            "    'Season_Total_Rainfall', 'Season_Mean_Temp', 'Season_Max_Temp',",
            "    'Season_Mean_Humidity', 'Season_Total_GDD', 'Season_Mean_Solar',",
            "]",
            "corr = df[num_cols].corr()",
            "",
            "fig, ax = plt.subplots(figsize=(10.5, 8.5))",
            "im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1)",
            "plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)",
            "ax.set_xticks(range(len(num_cols)))",
            "ax.set_yticks(range(len(num_cols)))",
            "ax.set_xticklabels(num_cols, rotation=45, ha='right', fontsize=9)",
            "ax.set_yticklabels(num_cols, fontsize=9)",
            "for i in range(len(num_cols)):",
            "    for j in range(len(num_cols)):",
            "        ax.text(j, i, f'{corr.values[i, j]:.2f}', ha='center', va='center', fontsize=7.5)",
            "ax.set_title('Correlation Heatmap — Agronomic, Soil & Seasonal Weather Features')",
            "plt.tight_layout()",
            "plt.savefig(BASE_DIR / 'reports' / 'eda_correlation_heatmap.png', dpi=180)",
            "plt.show()",
        ]),
        _md(["## 5. Interactive Rainfall vs. Yield Explorer"]),
        _code([
            "fig = px.scatter(",
            "    df, x='Season_Total_Rainfall', y='Yield', color='Crop', size='Area',",
            "    hover_data=['District', 'Year', 'Season', 'Season_Mean_Temp'],",
            "    title='Seasonal Rainfall vs. Crop Yield (Bubble Size = Cultivation Area)',",
            "    labels={'Season_Total_Rainfall': 'Cumulative Seasonal Rainfall (mm)', 'Yield': 'Yield (t/ha)'},",
            ")",
            "fig.show()",
        ]),
        _md([
            "## Key EDA Takeaways",
            "1. **Distinct Crop Yield Scales**: Potato (~18–25 t/ha) operates on a much higher yield scale than Rice, Wheat, and Maize (~2–5 t/ha), making crop encoding and feature scaling essential.",
            "2. **Strong Monsoon & Thermal Seasonality**: Monthly NASA POWER curves show sharp June–September rainfall peaks for Kharif crops versus cool, dry November–April windows for Rabi crops—justifying a **6-month sequential LSTM branch** instead of annual averages.",
            "3. **Temporal Autocorrelation**: `Prev_Year_Yield` correlates strongly with current yield, confirming that a **chronological train/val/test split** (Train <= 2013, Val 2014–2016, Test 2017–2019) is mandatory to prevent future leakage.",
        ]),
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (venv)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path = BASE_DIR / "notebooks" / "eda.ipynb"
    out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    print(f"Created EDA notebook -> {out_path}")


if __name__ == "__main__":
    build_notebook()