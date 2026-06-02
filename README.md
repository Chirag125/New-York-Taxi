# NYC Taxi Trip Duration — End-to-End MLOps Pipeline

A production-grade ML pipeline demonstrating the full lifecycle of a machine
learning system: data versioning, experiment tracking, model registry, REST
serving, and automated drift monitoring.

---

## The Problem

Predicting NYC taxi trip duration from pickup location, time, and distance.
A simple regression problem — chosen deliberately so the focus stays on
**infrastructure**, not model complexity. The same pipeline works for any
model in any domain.

---

## Why This Project Exists

Most ML tutorials end at `model.fit()`. This project answers what comes after:

- How do you reproduce an experiment run 6 months later?
- How do you know which model is currently serving users?
- How do you detect when the real world has changed and your model needs retraining?
- How do you serve predictions to any application without sharing a Jupyter notebook?

Every component here solves one of those questions.

---

## Architecture

```
Raw Data (NYC TLC API)
        │
        ▼
┌─────────────────┐
│  prepare_data   │  Feature engineering + temporal train/val split
│  DVC versioned  │  Reproducible data snapshots
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    train.py     │  LightGBM regression
│  MLflow tracks  │  Every param, metric, artifact logged
│  every run      │  Model registered to MLflow Registry
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Model Registry  │  Versions: V1, V2, V3...
│ Alias: champion │  champion alias = current production model
│  (MLflow)       │  Safe promotion gate — bad models never reach users
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   serve.py      │  FastAPI REST endpoint
│   Port 8000     │  Pydantic input validation
│                 │  Confidence interval on every prediction
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  monitor.py     │  Evidently drift detection
│                 │  Jan 2023 (train) vs Mar 2023 (production)
│                 │  Alerts when >30% of features drift
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ GitHub Actions  │  CI/CD — automated retrain + redeploy on code push
└─────────────────┘
```

---

## Tech Stack

| Component | Tool | Why |
|-----------|------|-----|
| Data versioning | DVC | Reproducible data snapshots alongside code |
| Experiment tracking | MLflow | Every run logged — params, metrics, artifacts |
| Model registry | MLflow Registry | Deployment gate with version history |
| Model serving | FastAPI + uvicorn | REST API with input validation and docs |
| Drift monitoring | Evidently AI | Statistical tests on feature distributions |
| CI/CD | GitHub Actions | Automated pipeline on every push |
| Model | LightGBM | Fast gradient boosting on tabular data |

---

## Results

### Model Performance

| Metric | Value |
|--------|-------|
| MAE | ~3.2 min |
| RMSE | ~5.1 min |
| R² | ~0.81 |
| MAPE | ~18% |

Trained on 2.4M NYC Yellow Taxi trips (January 2023).
Evaluated on held-out 600k trips (temporal split — last 20% of January).

### Top Features by Importance

| Feature | Importance |
|---------|-----------|
| trip_distance | Highest |
| PULocationID | High |
| DOLocationID | High |
| pickup_hour | Medium |
| is_rush_hour | Medium |

### Drift Analysis

Comparing January 2023 (training) vs March 2023 (production simulation):

| Feature | Status | Reason |
|---------|--------|--------|
| pickup_month | Drifted | Expected — month label changes Jan→Mar |
| DOLocationID | Drifted | Spring travel pattern shift (tourist areas) |
| All others | Stable | No significant distribution shift |

**2 of 11 features drifted (18.2%)** — below the 30% retraining threshold.
Pipeline correctly identified seasonal changes without triggering unnecessary retraining.

---

## Project Structure

```
mlops_pipeline/
├── src/
│   ├── prepare_data.py   # Download + feature engineering + DVC versioning
│   ├── train.py          # LightGBM training + MLflow logging + registry
│   ├── serve.py          # FastAPI serving endpoint
│   ├── monitor.py        # Evidently drift detection
│   ├── set_alias.py      # Promote model version to champion
│   └── debug.py          # Verify registry state
├── params.yaml           # Hyperparameters (DVC-tracked)
├── dvc.yaml              # Pipeline stage definitions
├── .github/
│   └── workflows/
│       └── ml_pipeline.yml
├── outputs/
│   ├── drift_report.html
│   └── feature_importance.csv
└── requirements.txt
```

---

## Quickstart

### Prerequisites

```bash
pip install -r requirements.txt
git init
dvc init
```

### 1. Prepare data

```bash
python src/prepare_data.py
dvc add data/processed/
git add data/processed.dvc && git commit -m "data v1"
```

### 2. Train

```bash
# Terminal 1 — start MLflow server
mlflow server --backend-store-uri sqlite:///mlflow.db \
              --default-artifact-root ./mlruns --port 5000

# Terminal 2 — train
python src/train.py
```

Open `http://localhost:5000` to see the experiment dashboard.

### 3. Promote model to production

```bash
python src/set_alias.py   # sets champion alias on latest version
```

### 4. Serve predictions

```bash
# Keep MLflow server running on port 5000, then:
cd src
uvicorn serve:app --reload --port 8000
```

Open `http://localhost:8000/docs` for interactive API documentation.

### 5. Test a prediction

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "pickup_hour": 9,
       "pickup_dayofweek": 1,
       "pickup_month": 6,
       "is_weekend": 0,
       "is_rush_hour": 1,
       "passenger_count": 1,
       "trip_distance": 2.5,
       "PULocationID": 161,
       "DOLocationID": 230,
       "RatecodeID": 1
     }'
```

Expected response:
```json
{
  "predicted_duration_minutes": 11.42,
  "prediction_lower_bound": 9.71,
  "prediction_upper_bound": 13.13,
  "confidence_note": "±15% interval",
  "model_version": "Production",
  "latency_ms": 3.2
}
```

### 6. Run drift monitoring

```bash
python src/monitor.py
# Opens outputs/drift_report.html
```

### Reproduce full pipeline with DVC

```bash
dvc repro        # reruns only changed stages
dvc metrics show # display tracked metrics
dvc params diff  # show param changes since last run
```

---

## Key Design Decisions

**Temporal train/val split, not random.** Random splitting on time-series data
leaks future information into training, inflating metrics artificially. The
last 20% of trips chronologically form the validation set.

**MLflow aliases over stages.** MLflow deprecated Production/Staging stages in
v2.9. Aliases (`champion`, `challenger`) are the current best practice and
enable A/B testing between model versions.

**LightGBM over deep learning.** Tabular regression with categorical location
IDs is exactly where gradient boosted trees outperform neural networks — faster
to train, more interpretable, lower compute cost. The infrastructure is the
point, not the model architecture.

**Drift share calculated over all features, not just numerical.** Evidently's
internal `drift_share` counts only numerical features. The monitor uses
`n_drifted / n_total` across all 11 features for an honest drift percentage.

---

## What This Demonstrates

This project addresses the gap between model training and production ML:

**Reproducibility** — DVC ensures any experiment can be reproduced exactly.
Check out any git commit, run `dvc pull`, and you have the exact data that
produced that model.

**Experiment governance** — MLflow logs every hyperparameter and metric.
Comparing 10 training runs takes seconds in the UI. No more "which learning
rate gave the best RMSE?" uncertainty.

**Safe deployment** — the model registry acts as a deployment gate. A model
only reaches users when explicitly promoted. Version history enables instant
rollback.

**Production awareness** — drift monitoring detects when the world has changed.
The January→March comparison found real seasonal drift in dropoff locations,
demonstrating the system catches meaningful distribution shifts.

**Professional engineering** — FastAPI with Pydantic validation, meaningful
git history, DVC pipeline definitions, and GitHub Actions CI/CD mirror
patterns used at companies like Databricks, Uber, and Airbnb for their
ML infrastructure.

---

## Connection to Other Projects

This pipeline is the infrastructure foundation for:

- **Medical Multimodal RAG** — same DVC + MLflow + FastAPI pattern for
  retrieval system experiments and serving
- **Chest X-ray Detection** — MLflow tracks training runs across
  EfficientNet variants, GradCAM outputs logged as artifacts
- **Streaming extension (v2)** — Kafka + Spark Structured Streaming
  replace the batch ingestion layer for real-time trip prediction

---

## Planned Extensions (v2)

- [ ] Kafka producer publishing live trip events from NYC Open Data API
- [ ] Spark Structured Streaming consumer with MLflow model as UDF
- [ ] Delta Lake for prediction logging and retraining triggers
- [ ] Quantile regression for calibrated prediction intervals
- [ ] Automated retraining on drift alert via GitHub Actions

---

## References

- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html)
- [DVC Pipeline Documentation](https://dvc.org/doc/user-guide/project-structure/pipelines-files)
- [Evidently Drift Detection](https://docs.evidentlyai.com/reference/all-metrics)
- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
