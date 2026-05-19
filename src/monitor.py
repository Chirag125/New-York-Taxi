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

    print(f"
Drift summary:")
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
    print("
Open outputs/drift_report.html to see the full interactive report.")