"""
FastAPI serving endpoint for the NYC Taxi duration model.

Loads the latest production model from MLflow registry.
Provides prediction + input validation + confidence interval.

Run:
    uvicorn src.serve:app --reload --port 8000

Test:
    curl -X POST "http://localhost:8000/predict" \
         -H "Content-Type: application/json" \
         -d '{"pickup_hour": 9, "pickup_dayofweek": 1, "pickup_month": 6,
               "is_weekend": 0, "is_rush_hour": 1, "passenger_count": 1,
               "trip_distance": 2.5, "PULocationID": 161,
               "DOLocationID": 230, "RatecodeID": 1}'
"""

import mlflow.lightgbm
import pandas as pd
import numpy as np
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
from prepare_data import FEATURE_COLS


app = FastAPI(
    title="NYC Taxi Duration Predictor",
    description="Predicts taxi trip duration in minutes using LightGBM",
    version="1.0.0"
)

# Load model at startup
MODEL_URI = "models:/nyc-taxi-duration-model/Production"
model = None


@app.on_event("startup")
async def load_model():
    global model
    try:
        model = mlflow.lightgbm.load_model(MODEL_URI)
        print(f"Model loaded from: {MODEL_URI}")
    except Exception as e:
        print(f"Warning: Could not load from registry: {e}")
        print("Falling back to latest MLflow run...")
        client = mlflow.tracking.MlflowClient()
        runs = client.search_runs("1", order_by=["metrics.rmse ASC"], max_results=1)
        if runs:
            model_uri = f"runs:/{runs[0].info.run_id}/model"
            model = mlflow.lightgbm.load_model(model_uri)
            print(f"Loaded from run: {runs[0].info.run_id}")


class PredictionRequest(BaseModel):
    pickup_hour: int = Field(..., ge=0, le=23, description="Hour of pickup (0-23)")
    pickup_dayofweek: int = Field(..., ge=0, le=6, description="Day of week (0=Mon)")
    pickup_month: int = Field(..., ge=1, le=12)
    is_weekend: int = Field(..., ge=0, le=1)
    is_rush_hour: int = Field(..., ge=0, le=1)
    passenger_count: int = Field(..., ge=1, le=6)
    trip_distance: float = Field(..., gt=0, le=50, description="Distance in miles")
    PULocationID: int = Field(..., ge=1, le=265, description="Pickup location zone")
    DOLocationID: int = Field(..., ge=1, le=265, description="Dropoff location zone")
    RatecodeID: int = Field(1, ge=1, le=6)

    @validator('trip_distance')
    def distance_reasonable(cls, v):
        if v > 50:
            raise ValueError("Trip distance seems unrealistic (>50 miles)")
        return v


class PredictionResponse(BaseModel):
    predicted_duration_minutes: float
    prediction_lower_bound: float
    prediction_upper_bound: float
    confidence_note: str
    model_version: str
    latency_ms: float


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.time()

    # Build feature dataframe
    features = pd.DataFrame([request.dict()])[FEATURE_COLS]

    # Point prediction
    prediction = float(model.predict(features)[0])

    # Simple uncertainty: ±15% as a proxy
    # In production: use quantile regression or conformal prediction
    margin = prediction * 0.15
    lower = max(1.0, prediction - margin)
    upper = prediction + margin

    latency = (time.time() - start) * 1000

    return PredictionResponse(
        predicted_duration_minutes=round(prediction, 2),
        prediction_lower_bound=round(lower, 2),
        prediction_upper_bound=round(upper, 2),
        confidence_note="±15% interval (proxy). Use quantile regression for calibrated intervals.",
        model_version="Production",
        latency_ms=round(latency, 2)
    )


@app.get("/model-info")
def model_info():
    """Return model metadata — useful for debugging."""
    return {
        "model_uri": MODEL_URI,
        "feature_columns": FEATURE_COLS,
        "target": "trip_duration_minutes",
        "description": "LightGBM regressor trained on NYC Yellow Taxi 2023"
    }