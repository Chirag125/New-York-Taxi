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

        print("
Validation metrics:")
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
        print(f"
MLflow run ID: {run_id}")
        print(f"Val MAE: {metrics['mae']:.2f} min | RMSE: {metrics['rmse']:.2f} min")
        print("Model registered to MLflow Model Registry.")

    return metrics


if __name__ == '__main__':
    os.makedirs("outputs", exist_ok=True)
    train()