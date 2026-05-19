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