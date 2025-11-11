"""
Training script for MLP and LSTM streamflow forecasting models.

This script loads a processed CSV, scales features, trains either an MLP or LSTM
model with early stopping and checkpointing, and saves the best model, scaler,
and training history.
"""

import os
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
except (ImportError, ModuleNotFoundError):
    from keras.callbacks import EarlyStopping, ModelCheckpoint

from data_prep import train_val_test_split, scale_datasets
from models import build_mlp, build_lstm
from utils import save_scaler, save_model, ensure_dir, setup_logger, set_random_seed


# Module-level logger
logger = setup_logger(__name__)


def load_processed_data(csv_path: str) -> pd.DataFrame:
    """
    Load processed CSV with discharge and lag features.

    Parameters
    ----------
    csv_path : str
        Path to processed CSV from data_prep.py.

    Returns
    -------
    pd.DataFrame
        DataFrame with index and columns including 'discharge' and lag_* features.
    """
    logger.info(f"Loading processed data from {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Processed CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, parse_dates=[0], index_col=0)
    df = df.sort_index()
    logger.info(f"Loaded data shape: {df.shape}")
    return df


def prepare_data_splits(
    df: pd.DataFrame,
    train_end: str = "2016-12-31",
    val_end: str = "2018-12-31"
):
    """
    Split processed data into train/val/test and scale.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame with discharge and lag_* columns.
    train_end : str
        End date for train set (YYYY-MM-DD).
    val_end : str
        End date for validation set (YYYY-MM-DD).

    Returns
    -------
    tuple
        (X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols)
    """
    logger.info("Splitting and scaling data...")

    train, val, test = train_val_test_split(df, train_end=train_end, val_end=val_end)
    X_train, y_train, X_val, y_val, X_test, y_test, scaler = scale_datasets(train, val, test)

    feature_cols = sorted([c for c in df.columns if c.startswith("lag_")])

    return X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols


def plot_training_history(history, output_path: str) -> str:
    """
    Plot training and validation loss curves.

    Parameters
    ----------
    history : tf.keras.callbacks.History
        Training history from model.fit().
    output_path : str
        Path to save figure.

    Returns
    -------
    str
        Path where figure was saved.
    """
    ensure_dir(os.path.dirname(output_path) or '.')

    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()

    logger.info(f"Saved training curve to {output_path}")
    return output_path


def main():
    """CLI entry point for model training."""
    parser = argparse.ArgumentParser(
        description="Train MLP or LSTM for streamflow forecasting"
    )
    parser.add_argument(
        "--processed",
        required=True,
        help="Path to processed CSV from data_prep.py"
    )
    parser.add_argument(
        "--model",
        choices=["mlp", "lstm"],
        default="mlp",
        help="Model architecture: mlp or lstm (default: mlp)"
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join("..", "outputs"),
        help="Output directory for models, scalers, and figures"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Batch size (default: 32)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Early stopping patience in epochs (default: 8)"
    )
    args = parser.parse_args()

    # Set random seed
    set_random_seed(args.seed)

    # Create output directories
    outdir = os.path.abspath(args.outdir)
    ensure_dir(os.path.join(outdir, "models"))
    ensure_dir(os.path.join(outdir, "figures"))

    logger.info(f"Training {args.model.upper()} model")
    logger.info(f"Output directory: {outdir}")

    # Load and prepare data
    df = load_processed_data(args.processed)
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols = prepare_data_splits(df)

    logger.info(f"Feature columns: {feature_cols}")
    logger.info(f"Number of features: {len(feature_cols)}")

    # Build model
    if args.model == "mlp":
        input_dim = X_train.shape[1]
        logger.info(f"Building MLP with input_dim={input_dim}")
        model = build_mlp(input_dim=input_dim)
        X_train_model = X_train
        X_val_model = X_val
        X_test_model = X_test
    else:  # LSTM
        timesteps = X_train.shape[1]
        logger.info(f"Building LSTM with timesteps={timesteps}")
        model = build_lstm(timesteps=timesteps, features=1)
        # Reshape for LSTM: (samples, timesteps, features)
        X_train_model = X_train.reshape((X_train.shape[0], timesteps, 1))
        X_val_model = X_val.reshape((X_val.shape[0], timesteps, 1))
        X_test_model = X_test.reshape((X_test.shape[0], timesteps, 1))

    logger.info("Model architecture:")
    model.summary()

    # Define callbacks
    model_checkpoint_path = os.path.join(outdir, "models", f"best_{args.model}.h5")
    cb_es = EarlyStopping(
        monitor="val_loss",
        patience=args.patience,
        restore_best_weights=True,
        verbose=1
    )
    cb_ckpt = ModelCheckpoint(
        model_checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    # Train model
    logger.info("Starting training...")
    history = model.fit(
        X_train_model, y_train,
        validation_data=(X_val_model, y_val),
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=[cb_es, cb_ckpt],
        verbose=1
    )

    # Save artifacts
    logger.info("Saving model artifacts...")

    # Save best model
    save_model(model, model_checkpoint_path)
    logger.info(f"Saved best model to {model_checkpoint_path}")

    # Save scaler
    scaler_path = os.path.join(outdir, "models", f"scaler_{args.model}.pkl")
    save_scaler(scaler, scaler_path)
    logger.info(f"Saved scaler to {scaler_path}")

    # Save training history
    history_path = os.path.join(outdir, "models", f"history_{args.model}.npz")
    np.savez(history_path, **history.history)
    logger.info(f"Saved history to {history_path}")

    # Plot and save training curve
    fig_path = os.path.join(outdir, "figures", f"training_curve_{args.model}.png")
    plot_training_history(history, fig_path)

    logger.info("Training complete!")
    logger.info(f"All artifacts saved to {outdir}")


if __name__ == "__main__":
    main()
