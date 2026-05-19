"""
mlops_pipeline/
├── data/
│   └── .gitignore          # DVC tracks data, git ignores it
├── src/
│   ├── prepare_data.py     # download + version with DVC
│   ├── train.py            # train + log to MLflow
│   ├── evaluate.py         # eval registered model
│   ├── serve.py            # FastAPI serving endpoint
│   └── monitor.py          # Evidently drift detection
├── .dvc/                   # DVC config (auto-generated)
├── dvc.yaml                # pipeline definition
├── params.yaml             # hyperparameters (DVC-tracked)
├── .github/
│   └── workflows/
│       └── ml_pipeline.yml # GitHub Actions CI/CD
└── requirements.txt

Setup (run once):
    pip install dvc mlflow fastapi uvicorn evidently scikit-learn
    pip install lightgbm pandas numpy pyarrow
    dvc init
    git add .dvc .gitignore
    git commit -m "init DVC"
"""

# ============================================================
# src/prepare_data.py
# ============================================================
PREPARE_DATA = '''
"""
Prepares NYC Yellow Taxi data for trip duration prediction.
Data source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
Parquet files — no signup needed.

DVC tracks versions of the processed dataset, not the raw files.
Run:
    python src/prepare_data.py
    dvc add data/processed/
    git add data/processed.dvc .gitignore
    git commit -m "add processed data v1"
"""

import pandas as pd
import numpy as np
import os
import requests
from pathlib import Path


RAW_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet"
RAW_PATH = "data/raw/yellow_tripdata_2023-01.parquet"
TRAIN_PATH = "data/processed/train.parquet"
VAL_PATH = "data/processed/val.parquet"


def download_data():
    """Download NYC Taxi parquet — ~50MB per month."""
    os.makedirs("data/raw", exist_ok=True)
    if not os.path.exists(RAW_PATH):
        print(f"Downloading {RAW_URL}...")
        r = requests.get(RAW_URL, stream=True)
        with open(RAW_PATH, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete.")
    else:
        print("Raw data already exists.")


def engineer_features(df):
    """
    Feature engineering for trip duration prediction.
    Target: trip_duration_minutes
    Features: pickup hour, day of week, distance proxy, passenger count, etc.
    """
    df = df.copy()

    # Parse timestamps
    df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'])
    df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'])

    # Target: duration in minutes
    df['trip_duration_minutes'] = (
        df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']
    ).dt.total_seconds() / 60

    # Features from pickup time
    df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
    df['pickup_dayofweek'] = df['tpep_pickup_datetime'].dt.dayofweek
    df['pickup_month'] = df['tpep_pickup_datetime'].dt.month
    df['is_weekend'] = (df['pickup_dayofweek'] >= 5).astype(int)
    df['is_rush_hour'] = df['pickup_hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)

    # Spatial features
    df['pickup_longitude'] = df.get('pickup_longitude', df.get('PULocationID', 0))
    df['dropoff_longitude'] = df.get('dropoff_longitude', df.get('DOLocationID', 0))

    # Use location IDs as categorical features
    df['PULocationID'] = df['PULocationID'].astype(int)
    df['DOLocationID'] = df['DOLocationID'].astype(int)

    # Passenger count — clip outliers
    df['passenger_count'] = df['passenger_count'].clip(1, 6).fillna(1)

    # Filter unrealistic trips
    df = df[
        (df['trip_duration_minutes'] >= 1) &
        (df['trip_duration_minutes'] <= 120) &
        (df['trip_distance'] > 0) &
        (df['trip_distance'] < 50)
    ]

    return df


FEATURE_COLS = [
    'pickup_hour', 'pickup_dayofweek', 'pickup_month',
    'is_weekend', 'is_rush_hour', 'passenger_count',
    'trip_distance', 'PULocationID', 'DOLocationID',
    'RatecodeID'
]
TARGET_COL = 'trip_duration_minutes'


def prepare():
    download_data()

    print("Loading raw data...")
    df = pd.read_parquet(RAW_PATH)
    print(f"Raw rows: {len(df):,}")

    print("Engineering features...")
    df = engineer_features(df)
    print(f"After filtering: {len(df):,}")

    # Fill missing RatecodeID
    df['RatecodeID'] = df['RatecodeID'].fillna(1).astype(int)

    # Keep only needed columns
    keep_cols = FEATURE_COLS + [TARGET_COL]
    df = df[keep_cols].dropna()

    # Train/val split — use temporal split (first 80% = train, last 20% = val)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]

    os.makedirs("data/processed", exist_ok=True)
    train_df.to_parquet(TRAIN_PATH, index=False)
    val_df.to_parquet(VAL_PATH, index=False)

    print(f"Train: {len(train_df):,} rows → {TRAIN_PATH}")
    print(f"Val:   {len(val_df):,} rows → {VAL_PATH}")
    print("Data preparation complete.")


if __name__ == '__main__':
    prepare()
'''

# ============================================================
# src/train.py
# ============================================================
TRAIN_PY = '''
"""
Train a LightGBM model for trip duration prediction.
Logs all parameters, metrics, and the model artifact to MLflow.
Registers the best model to the MLflow Model Registry.

Run:
    python src/train.py
    mlflow ui  # open localhost:5000 to see experiments
"""

import mlflow
import mlflow.lightgbm
import lightgbm as lgb
import pandas as pd
import numpy as np
import yaml
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from prepare_data import FEATURE_COLS, TARGET_COL, TRAIN_PATH, VAL_PATH


def load_params():
    """Load hyperparameters from params.yaml — tracked by DVC."""
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    return params.get("train", {})


def evaluate(y_true, y_pred):
    """Compute regression metrics for trip duration."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def train():
    params = load_params()
    print(f"Training with params: {params}")

    # Load data
    train_df = pd.read_parquet(TRAIN_PATH)
    val_df = pd.read_parquet(VAL_PATH)

    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_val = val_df[FEATURE_COLS]
    y_val = val_df[TARGET_COL]

    # LightGBM datasets
    train_data = lgb.Dataset(X_train, label=y_train,
                              categorical_feature=['PULocationID', 'DOLocationID',
                                                   'RatecodeID'])
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    # MLflow experiment
    mlflow.set_experiment("nyc-taxi-duration")

    with mlflow.start_run(run_name=f"lgbm_lr{params.get('learning_rate', 0.05)}"):

        # Log all params
        mlflow.log_params(params)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))
        mlflow.log_param("n_features", len(FEATURE_COLS))

        lgb_params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": params.get("learning_rate", 0.05),
            "num_leaves": params.get("num_leaves", 63),
            "max_depth": params.get("max_depth", -1),
            "min_child_samples": params.get("min_child_samples", 20),
            "feature_fraction": params.get("feature_fraction", 0.8),
            "bagging_fraction": params.get("bagging_fraction", 0.8),
            "bagging_freq": params.get("bagging_freq", 5),
            "reg_alpha": params.get("reg_alpha", 0.1),
            "reg_lambda": params.get("reg_lambda", 0.1),
            "verbosity": -1,
            "random_state": 42
        }

        # Train with early stopping
        callbacks = [lgb.early_stopping(50), lgb.log_evaluation(50)]
        model = lgb.train(
            lgb_params,
            train_data,
            num_boost_round=params.get("n_estimators", 500),
            valid_sets=[val_data],
            callbacks=callbacks
        )

        # Evaluate
        val_preds = model.predict(X_val)
        metrics = evaluate(y_val.values, val_preds)

        print("\nValidation metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
            mlflow.log_metric(k, v)

        # Log feature importance as artifact
        importance_df = pd.DataFrame({
            'feature': FEATURE_COLS,
            'importance': model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)
        importance_df.to_csv("outputs/feature_importance.csv", index=False)
        mlflow.log_artifact("outputs/feature_importance.csv")

        # Log model to MLflow
        mlflow.lightgbm.log_model(
            model,
            artifact_path="model",
            registered_model_name="nyc-taxi-duration-model"
        )

        run_id = mlflow.active_run().info.run_id
        print(f"\nMLflow run ID: {run_id}")
        print(f"Val MAE: {metrics['mae']:.2f} min | RMSE: {metrics['rmse']:.2f} min")
        print("Model registered to MLflow Model Registry.")

    return metrics


if __name__ == '__main__':
    os.makedirs("outputs", exist_ok=True)
    train()
'''

# ============================================================
# src/serve.py
# ============================================================
SERVE_PY = '''
"""
FastAPI serving endpoint for the NYC Taxi duration model.

Loads the latest production model from MLflow registry.
Provides prediction + input validation + confidence interval.

Run:
    uvicorn src.serve:app --reload --port 8000

Test:
    curl -X POST "http://localhost:8000/predict" \\
         -H "Content-Type: application/json" \\
         -d \'{"pickup_hour": 9, "pickup_dayofweek": 1, "pickup_month": 6,
               "is_weekend": 0, "is_rush_hour": 1, "passenger_count": 1,
               "trip_distance": 2.5, "PULocationID": 161,
               "DOLocationID": 230, "RatecodeID": 1}\'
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
'''

# ============================================================
# src/monitor.py
# ============================================================
MONITOR_PY = '''
"""
Data drift monitoring using Evidently AI.

Simulates drift by comparing January 2023 (reference/training data)
against March 2023 (current data) — real seasonal drift exists here.

In production: run this on a schedule (daily/weekly),
alert when drift score exceeds threshold.

Run:
    python src/monitor.py
    # Opens drift_report.html in browser
"""

import pandas as pd
import numpy as np
import requests
import os
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, RegressionPreset
from evidently.metrics import DatasetDriftMetric, DataDriftTable
from prepare_data import FEATURE_COLS, TARGET_COL, TRAIN_PATH


# Reference data: training set (Jan 2023)
# Current data: simulate with March 2023 data (download separately)
CURRENT_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-03.parquet"
CURRENT_PATH = "data/raw/yellow_tripdata_2023-03.parquet"


def download_current_data():
    """Download March 2023 data to simulate production drift."""
    if not os.path.exists(CURRENT_PATH):
        print("Downloading March 2023 data for drift simulation...")
        r = requests.get(CURRENT_URL, stream=True)
        with open(CURRENT_PATH, 'wb') as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)


def prepare_current_data():
    """Apply same feature engineering to current data."""
    from prepare_data import engineer_features
    df = pd.read_parquet(CURRENT_PATH)
    df = engineer_features(df)
    df['RatecodeID'] = df['RatecodeID'].fillna(1).astype(int)
    keep = FEATURE_COLS + [TARGET_COL]
    return df[keep].dropna().sample(5000, random_state=42)  # sample for speed


def run_drift_report(reference_data, current_data, model=None):
    """
    Generate Evidently drift report.

    Checks:
    - Feature drift: has the distribution of each input feature changed?
    - Prediction drift: has the model output distribution changed?
    - Target drift: has the actual target distribution changed?
    """
    column_mapping = ColumnMapping(
        target=TARGET_COL,
        numerical_features=[c for c in FEATURE_COLS
                             if c not in ['PULocationID', 'DOLocationID',
                                          'RatecodeID', 'is_weekend',
                                          'is_rush_hour']],
        categorical_features=['PULocationID', 'DOLocationID', 'RatecodeID',
                               'is_weekend', 'is_rush_hour']
    )

    # Add model predictions if model is provided
    if model:
        reference_data['prediction'] = model.predict(reference_data[FEATURE_COLS])
        current_data['prediction'] = model.predict(current_data[FEATURE_COLS])
        column_mapping.prediction = 'prediction'

    # Build report
    report = Report(metrics=[
        DataDriftPreset(),
        DatasetDriftMetric(),
        DataDriftTable(),
    ])

    report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping
    )

    os.makedirs("outputs", exist_ok=True)
    report.save_html("outputs/drift_report.html")
    print("Drift report saved: outputs/drift_report.html")

    # Extract drift summary programmatically
    result = report.as_dict()
    drift_share = result['metrics'][1]['result']['drift_share']
    n_drifted = result['metrics'][1]['result']['number_of_drifted_columns']
    n_total = result['metrics'][1]['result']['number_of_columns']

    print(f"\nDrift summary:")
    print(f"  Drifted features: {n_drifted}/{n_total} ({drift_share*100:.1f}%)")

    # Alert threshold — customise based on your use case
    if drift_share > 0.3:
        print("  ⚠  ALERT: >30% of features drifted. Consider retraining.")
    else:
        print("  ✓  Drift within acceptable bounds.")

    return drift_share


if __name__ == '__main__':
    print("Loading reference data (training set)...")
    reference = pd.read_parquet(TRAIN_PATH).sample(5000, random_state=42)

    download_current_data()
    print("Preparing current data (March 2023)...")
    current = prepare_current_data()

    print("Running drift analysis...")
    run_drift_report(reference, current)
    print("\nOpen outputs/drift_report.html to see the full interactive report.")
'''

# ============================================================
# params.yaml
# ============================================================
PARAMS_YAML = """# params.yaml — tracked by DVC
# Change these values and run: dvc repro
# DVC will detect the change and re-run affected stages

train:
  learning_rate: 0.05
  num_leaves: 63
  max_depth: -1
  min_child_samples: 20
  feature_fraction: 0.8
  bagging_fraction: 0.8
  bagging_freq: 5
  reg_alpha: 0.1
  reg_lambda: 0.1
  n_estimators: 500
"""

# ============================================================
# dvc.yaml — pipeline definition
# ============================================================
DVC_YAML = """# dvc.yaml — defines the ML pipeline
# Run: dvc repro
# DVC runs only stages whose dependencies have changed

stages:
  prepare:
    cmd: python src/prepare_data.py
    deps:
      - src/prepare_data.py
    outs:
      - data/processed/train.parquet
      - data/processed/val.parquet

  train:
    cmd: python src/train.py
    deps:
      - src/train.py
      - data/processed/train.parquet
      - data/processed/val.parquet
      - params.yaml
    params:
      - train
    metrics:
      - outputs/metrics.json:
          cache: false
    outs:
      - outputs/feature_importance.csv

  monitor:
    cmd: python src/monitor.py
    deps:
      - src/monitor.py
      - data/processed/train.parquet
    outs:
      - outputs/drift_report.html:
          cache: false
"""

# ============================================================
# .github/workflows/ml_pipeline.yml
# ============================================================
GITHUB_ACTIONS = """# .github/workflows/ml_pipeline.yml
# CI/CD pipeline — ties to your Amex Jenkins → GitHub Actions migration

name: ML Pipeline

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test-and-train:
    runs-on: ubuntu-latest

    steps:
    - uses: actions/checkout@v3

    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.10'

    - name: Install dependencies
      run: pip install -r requirements.txt

    - name: Run data validation tests
      run: python -m pytest tests/ -v

    - name: Check for data drift (DVC)
      run: |
        dvc pull data/processed/ --run-cache
        python src/monitor.py

    - name: Retrain if params changed
      run: dvc repro train
      # DVC only reruns if params.yaml or data changed

    - name: Register model if metrics improved
      run: python src/evaluate.py --register-if-better

    - name: Build and push Docker image
      if: github.ref == 'refs/heads/main'
      run: |
        docker build -t nyc-taxi-predictor .
        # docker push ... (add registry credentials as GitHub secrets)
"""

# Write all files
import os

files = {
    "src/prepare_data.py": PREPARE_DATA,
    "src/train.py": TRAIN_PY,
    "src/serve.py": SERVE_PY,
    "src/monitor.py": MONITOR_PY,
    "params.yaml": PARAMS_YAML,
    "dvc.yaml": DVC_YAML,
    ".github/workflows/ml_pipeline.yml": GITHUB_ACTIONS,
}

for path, content in files.items():
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.strip())
    print(f"Written: {path}")
