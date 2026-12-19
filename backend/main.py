import io
import json
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import joblib
import keras
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from configs.config import (
    BEST_BASELINE_PATH,
    LSTM_MODEL_PATH,
    METRICS_PATH,
    PREPROCESSOR_PATH,
    SAVED_MODELS_DIR,
    SEQUENCE_LENGTH,
)
from database.db import get_prediction_history, init_db, save_prediction
from utils.explainability import explain_single_prediction

# Global in-memory model registry
STATE: Dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    STATE["preprocessor"] = joblib.load(PREPROCESSOR_PATH)
    STATE["xgb_model"] = joblib.load(BEST_BASELINE_PATH)
    STATE["lstm_model"] = keras.models.load_model(LSTM_MODEL_PATH)
    STATE["metrics"] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    meta_path = SAVED_MODELS_DIR / "model_metadata.json"
    STATE["metadata"] = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {"model_version": "1.0.0", "lstm_residual_std": 1.0}
    )
    yield
    STATE.clear()


app = FastAPI(
    title="Smart Crop Yield Prediction API",
    description="Multi-Input LSTM & XGBoost crop yield forecasting with Explainable AI (SHAP).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WeatherStep(BaseModel):
    Temperature: float = Field(..., ge=-10, le=55, description="Mean monthly temperature (°C)")
    Rainfall: float = Field(..., ge=0, le=1500, description="Monthly rainfall (mm)")
    Humidity: float = Field(..., ge=0, le=100, description="Relative humidity (%)")
    Wind_Speed: float = Field(..., ge=0, le=40, description="Wind speed (m/s)")
    Pressure: float = Field(..., ge=85, le=110, description="Surface pressure (kPa)")
    Solar_Radiation: float = Field(..., ge=0, le=40, description="Solar radiation (MJ/m²/day)")
    Sunshine_Hours: float = Field(..., ge=0, le=16, description="Sunshine hours/day")


class PredictionRequest(BaseModel):
    State: str = Field(..., examples=["West Bengal"])
    District: str = Field(..., examples=["Purba Medinipur"])
    Crop: str = Field(..., examples=["Rice"])
    Season: str = Field(..., examples=["Kharif"])
    Area: float = Field(..., gt=0, examples=[12500.0])
    Nitrogen: float = Field(..., ge=0, le=300, examples=[85.0])
    Phosphorus: float = Field(..., ge=0, le=200, examples=[48.0])
    Potassium: float = Field(..., ge=0, le=250, examples=[55.0])
    Soil_Moisture: float = Field(..., ge=0, le=100, examples=[38.0])
    Soil_pH: float = Field(..., ge=3.0, le=10.0, examples=[6.5])
    Prev_Year_Yield: Optional[float] = Field(None, gt=0, examples=[3.45])
    weather_sequence: List[WeatherStep] = Field(
        ..., min_length=SEQUENCE_LENGTH, max_length=SEQUENCE_LENGTH
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_version": STATE["metadata"].get("model_version", "1.0.0"),
        "models_loaded": ["Multi-Input LSTM", "XGBoost"],
    }


@app.get("/metrics")
def get_metrics():
    return STATE["metrics"]


@app.post("/predict")
def predict_yield(req: PredictionRequest):
    preprocessor = STATE["preprocessor"]
    lstm_model = STATE["lstm_model"]
    xgb_model = STATE["xgb_model"]
    meta = STATE["metadata"]

    static_input = req.model_dump(exclude={"weather_sequence"})
    if static_input["Prev_Year_Yield"] is None:
        static_input.pop("Prev_Year_Yield")
    weather_seq = [step.model_dump() for step in req.weather_sequence]

    X_seq, X_static, X_tab = preprocessor.transform_single(static_input, weather_seq)

    lstm_pred = max(0.1, float(lstm_model.predict([X_seq, X_static], verbose=0).ravel()[0]))
    xgb_pred = max(0.1, float(xgb_model.predict(X_tab).ravel()[0]))

    # 95% confidence band from test residual std & cross-model agreement score
    res_std = float(meta.get("lstm_residual_std", 1.0))
    margin = 1.96 * res_std
    conf_low = round(max(0.0, lstm_pred - margin), 3)
    conf_high = round(lstm_pred + margin, 3)

    rel_diff = abs(lstm_pred - xgb_pred) / max(lstm_pred, xgb_pred, 1e-6)
    confidence_score = round(max(50.0, min(98.5, (1.0 - rel_diff) * 100.0)), 1)

    top_drivers = explain_single_prediction(
        xgb_model=xgb_model,
        X_tab_single=X_tab,
        feature_names=preprocessor.tab_feature_names_,
        top_k=6,
    )

    saved = save_prediction({
        "state": req.State,
        "district": req.District,
        "crop": req.Crop,
        "season": req.Season,
        "area": req.Area,
        "lstm_yield": round(lstm_pred, 3),
        "xgboost_yield": round(xgb_pred, 3),
        "confidence_low": conf_low,
        "confidence_high": conf_high,
        "confidence_score": confidence_score,
        "model_version": meta.get("model_version", "1.0.0"),
        "top_drivers": top_drivers,
    })

    return {
        **saved,
        "estimated_total_production_tonnes": round(lstm_pred * req.Area, 2),
        "unit": "tonnes/hectare",
    }


@app.get("/history")
def list_history(
    limit: int = Query(50, ge=1, le=200),
    crop: Optional[str] = Query(None),
):
    return {"records": get_prediction_history(limit=limit, crop=crop)}


@app.get("/report/{record_id}")
def download_pdf_report(record_id: str):
    records = get_prediction_history(limit=200)
    rec = next((r for r in records if r["id"] == record_id), None)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Prediction record '{record_id}' not found.")

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, height - 60, "Smart Crop Yield Prediction Report")

    pdf.setFont("Helvetica", 10)
    pdf.drawString(50, height - 82, f"Record ID: {rec['id']}   |   Timestamp (UTC): {rec['timestamp']}")
    pdf.line(50, height - 92, width - 50, height - 92)

    y = height - 125
    details = [
        ("Location", f"{rec['district']}, {rec['state']}"),
        ("Crop & Season", f"{rec['crop']} ({rec['season']})"),
        ("Cultivation Area", f"{rec['area']:,.1f} hectares"),
        ("Multi-Input LSTM Yield", f"{rec['lstm_yield']:.3f} tonnes/hectare"),
        ("XGBoost Baseline Yield", f"{rec['xgboost_yield']:.3f} tonnes/hectare"),
        ("95% Confidence Interval", f"{rec['confidence_low']:.3f} – {rec['confidence_high']:.3f} tonnes/hectare"),
        ("Model Agreement Score", f"{rec['confidence_score']:.1f}%"),
        ("Estimated Total Production", f"{rec['lstm_yield'] * rec['area']:,.2f} tonnes"),
    ]
    for label, val in details:
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawString(50, y, f"{label}:")
        pdf.setFont("Helvetica", 11)
        pdf.drawString(230, y, val)
        y -= 22

    y -= 15
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Top Explainable AI (SHAP) Drivers")
    y -= 22

    pdf.setFont("Helvetica", 10)
    for drv in rec.get("top_drivers", []):
        sign = "+" if drv["shap_impact"] >= 0 else ""
        pdf.drawString(60, y, f"- {drv['feature']}: {sign}{drv['shap_impact']} ({drv['direction']})")
        y -= 18

    pdf.showPage()
    pdf.save()
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=crop_yield_report_{record_id}.pdf"},
    )