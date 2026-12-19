# Smart Crop Yield Prediction using Multi-Input LSTM and Weather Data

An end-to-end AI system for pre-harvest crop yield forecasting that combines growing-season weather time-series with soil and agronomic parameters, benchmarked against traditional ML baselines and served through a FastAPI + Streamlit application with Explainable AI (SHAP).

## Architecture
- **Data Pipeline**: NASA POWER Agroclimatology API + district crop/soil records, chronological train/val/test split, Growing Degree Days (GDD), cumulative rainfall, rolling averages, and 6-step weather sequence builder.
- **Models**: Multi-Input Keras LSTM (weather sequence branch + static crop/soil branch) benchmarked against Linear Regression, Decision Tree, Random Forest, SVR, and XGBoost.
- **Explainable AI**: Exact TreeSHAP local/global feature attributions and `tf.GradientTape` temporal weather sensitivity heatmaps.
- **Serving & Storage**: FastAPI REST API (`/predict`, `/history`, `/metrics`, `/report/{id}` PDF export), SQLite (default) or MongoDB Atlas (`MONGODB_URI`), and an interactive Streamlit + Plotly dashboard.

## Quick Start

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Generate starter data (or add --fetch-nasa for live NASA POWER weather)
python -m utils.data_loader

# 2. Preprocess, train models, and generate evaluation/XAI charts
python -m preprocessing.pipeline
python -m models.baselines
python -m models.lstm_model
python -m utils.explainability

# 3. Initialize DB and run tests
python -m database.db
pytest -v

# 4. Launch Backend (Terminal 1) and Frontend (Terminal 2)
uvicorn backend.main:app --reload
streamlit run frontend/app.py