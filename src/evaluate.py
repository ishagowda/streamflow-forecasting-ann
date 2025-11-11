"""
Evaluation utilities for trained streamflow forecasting models.

This script loads trained models and scalers, evaluates them on test data,
computes performance metrics (MSE, MAE, R²), and generates visualizations.
"""

import os
import json
import argparse
import logging
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

from utils import load_model, load_scaler, ensure_dir, setup_logger


# Module-level logger
logger = setup_logger(__name__)


def load_data_and_scaler(processed_csv: str, scaler_path: str):
    """
    Load processed data and the fitted scaler.

    Parameters
    ----------
    processed_csv : str
        Path to processed CSV from data_prep.py.
    scaler_path : str
        Path to saved scaler pickle file.

    Returns
    -------
    tuple
        (df, X_scaled, y_true, scaler, feature_cols)
    """
    logger.info(f"Loading processed data from {processed_csv}")
    df = pd.read_csv(processed_csv, parse_dates=[0], index_col=0)
    df = df.sort_index()

    logger.info(f"Loading scaler from {scaler_path}")
    scaler = load_scaler(scaler_path)

    # Extract features and target
    feature_cols = sorted([c for c in df.columns if c.startswith("lag_")])
    X = df[feature_cols].values
    y_true = df["discharge"].values

    # Scale features using loaded scaler
    X_scaled = scaler.transform(X)

    logger.info(f"Data shape: {X_scaled.shape}, Target shape: {y_true.shape}")

    return df, X_scaled, y_true, scaler, feature_cols


def make_predictions(model, X_scaled: np.ndarray, model_type: str = "mlp") -> np.ndarray:
    """
    Generate predictions using trained model.

    Parameters
    ----------
    model : tf.keras.Model
        Loaded and compiled model.
    X_scaled : np.ndarray
        Scaled feature array.
    model_type : str
        Either 'mlp' or 'lstm' (determines input reshaping).

    Returns
    -------
    np.ndarray
        Predicted discharge values (1D array).
    """
    logger.info(f"Generating predictions using {model_type.upper()} model")

    if model_type == "mlp":
        X_model = X_scaled
    else:  # LSTM
        # Reshape: (samples, features) -> (samples, timesteps, features)
        X_model = X_scaled.reshape((X_scaled.shape[0], X_scaled.shape[1], 1))

    y_pred = model.predict(X_model, verbose=0).ravel()

    logger.info(f"Predictions shape: {y_pred.shape}")

    return y_pred


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute evaluation metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True discharge values.
    y_pred : np.ndarray
        Predicted discharge values.

    Returns
    -------
    dict
        Dictionary with keys: 'mse', 'rmse', 'mae', 'r2'
    """
    logger.info("Computing evaluation metrics...")

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    metrics = {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2)
    }

    logger.info(f"Metrics - MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

    return metrics


def plot_timeseries(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, output_path: str) -> str:
    """
    Plot true vs predicted discharge as time series.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with datetime index (for x-axis).
    y_true : np.ndarray
        True discharge values.
    y_pred : np.ndarray
        Predicted discharge values.
    output_path : str
        Path to save figure.

    Returns
    -------
    str
        Path where figure was saved.
    """
    ensure_dir(os.path.dirname(output_path) or '.')

    plt.figure(figsize=(14, 5))
    plt.plot(df.index, y_true, label="True Discharge", linewidth=2, alpha=0.8)
    plt.plot(df.index, y_pred, label="Predicted Discharge", linewidth=2, alpha=0.8, linestyle="--")
    plt.xlabel("Date")
    plt.ylabel("Discharge (cfs)")
    plt.title("True vs Predicted Streamflow (Time Series)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()

    logger.info(f"Saved time series plot to {output_path}")
    return output_path


def plot_scatter(y_true: np.ndarray, y_pred: np.ndarray, output_path: str) -> str:
    """
    Plot predicted vs true discharge as scatter plot.

    Parameters
    ----------
    y_true : np.ndarray
        True discharge values.
    y_pred : np.ndarray
        Predicted discharge values.
    output_path : str
        Path to save figure.

    Returns
    -------
    str
        Path where figure was saved.
    """
    ensure_dir(os.path.dirname(output_path) or '.')

    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.5, s=20)

    # Add perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect Prediction")

    plt.xlabel("True Discharge (cfs)")
    plt.ylabel("Predicted Discharge (cfs)")
    plt.title("Predicted vs True Discharge (Scatter)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()

    logger.info(f"Saved scatter plot to {output_path}")
    return output_path


def save_metrics(metrics: dict, output_path: str) -> str:
    """
    Save metrics to JSON file.

    Parameters
    ----------
    metrics : dict
        Metrics dictionary.
    output_path : str
        Path to save JSON (directory created if needed).

    Returns
    -------
    str
        Path where JSON was saved.
    """
    ensure_dir(os.path.dirname(output_path) or '.')

    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Saved metrics to {output_path}")
    return output_path


def main():
    """CLI entry point for model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained streamflow forecasting models"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to saved trained model"
    )
    parser.add_argument(
        "--scaler",
        required=True,
        help="Path to saved scaler pickle file"
    )
    parser.add_argument(
        "--processed",
        required=True,
        help="Path to processed CSV for evaluation"
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join("..", "outputs"),
        help="Output directory for figures and metrics"
    )
    parser.add_argument(
        "--model_type",
        choices=["mlp", "lstm"],
        default="mlp",
        help="Model type: mlp or lstm (default: mlp)"
    )
    args = parser.parse_args()

    # Create output directories
    outdir = os.path.abspath(args.outdir)
    ensure_dir(os.path.join(outdir, "figures"))
    ensure_dir(os.path.join(outdir, "logs"))

    logger.info(f"Evaluating {args.model_type.upper()} model")

    # Load model and data
    model = load_model(args.model)
    df, X_scaled, y_true, scaler, feature_cols = load_data_and_scaler(
        args.processed, args.scaler
    )

    # Make predictions
    y_pred = make_predictions(model, X_scaled, model_type=args.model_type)

    # Compute metrics
    metrics = compute_metrics(y_true, y_pred)

    # Generate visualizations
    ts_plot_path = os.path.join(outdir, "figures", f"timeseries_{args.model_type}.png")
    plot_timeseries(df, y_true, y_pred, ts_plot_path)

    scatter_plot_path = os.path.join(outdir, "figures", f"scatter_{args.model_type}.png")
    plot_scatter(y_true, y_pred, scatter_plot_path)

    # Save metrics
    metrics_path = os.path.join(outdir, "logs", f"metrics_{args.model_type}.json")
    save_metrics(metrics, metrics_path)

    logger.info("Evaluation complete!")
    logger.info(f"Results saved to {outdir}")

    # Print summary
    print("\n" + "="*50)
    print(f"Evaluation Results for {args.model_type.upper()}")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key.upper():6s}: {value:.6f}")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()
