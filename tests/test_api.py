from fastapi.testclient import TestClient

from backend.main import app


SAMPLE_PAYLOAD = {
    "State": "West Bengal",
    "District": "Purba Medinipur",
    "Crop": "Rice",
    "Season": "Kharif",
    "Area": 12000.0,
    "Nitrogen": 85.0,
    "Phosphorus": 48.0,
    "Potassium": 55.0,
    "Soil_Moisture": 38.0,
    "Soil_pH": 6.5,
    "Prev_Year_Yield": 3.4,
    "weather_sequence": [
        {"Temperature": 30.5, "Rainfall": 220.0, "Humidity": 78.0, "Wind_Speed": 3.2, "Pressure": 100.1, "Solar_Radiation": 16.5, "Sunshine_Hours": 7.4},
        {"Temperature": 29.0, "Rainfall": 310.0, "Humidity": 85.0, "Wind_Speed": 3.5, "Pressure": 100.0, "Solar_Radiation": 14.2, "Sunshine_Hours": 6.3},
        {"Temperature": 28.8, "Rainfall": 290.0, "Humidity": 84.0, "Wind_Speed": 3.1, "Pressure": 100.2, "Solar_Radiation": 14.8, "Sunshine_Hours": 6.6},
        {"Temperature": 28.2, "Rainfall": 210.0, "Humidity": 81.0, "Wind_Speed": 2.7, "Pressure": 100.4, "Solar_Radiation": 16.0, "Sunshine_Hours": 7.2},
        {"Temperature": 26.5, "Rainfall": 85.0,  "Humidity": 72.0, "Wind_Speed": 2.1, "Pressure": 100.8, "Solar_Radiation": 18.2, "Sunshine_Hours": 8.4},
        {"Temperature": 22.8, "Rainfall": 25.0,  "Humidity": 64.0, "Wind_Speed": 1.8, "Pressure": 101.2, "Solar_Radiation": 19.0, "Sunshine_Hours": 8.8},
    ],
}


def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert "Multi-Input LSTM" in body["models_loaded"]


def test_metrics_endpoint():
    with TestClient(app) as client:
        res = client.get("/metrics")
        assert res.status_code == 200
        body = res.json()
        assert "Multi-Input LSTM" in body
        assert "XGBoost" in body


def test_predict_history_and_pdf_report():
    with TestClient(app) as client:
        pred_res = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert pred_res.status_code == 200
        pred = pred_res.json()

        assert pred["lstm_yield"] > 0
        assert pred["xgboost_yield"] > 0
        assert len(pred["top_drivers"]) == 6
        assert pred["confidence_high"] >= pred["confidence_low"]

        hist_res = client.get("/history", params={"limit": 5, "crop": "Rice"})
        assert hist_res.status_code == 200
        assert len(hist_res.json()["records"]) >= 1

        pdf_res = client.get(f"/report/{pred['id']}")
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content.startswith(b"%PDF")


def test_predict_rejects_short_weather_sequence():
    bad_payload = {**SAMPLE_PAYLOAD, "weather_sequence": SAMPLE_PAYLOAD["weather_sequence"][:2]}
    with TestClient(app) as client:
        res = client.post("/predict", json=bad_payload)
        assert res.status_code == 422