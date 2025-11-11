"""
Data preparation utilities for streamflow forecasting.

This module loads raw USGS CSV exports, cleans missing values, resamples to daily
frequency, creates lag features, and prepares data for modeling with optional
train/val/test splitting and scaling.
"""

import os
import argparse
import logging
from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from utils import ensure_dir, setup_logger


# Module-level logger
logger = setup_logger(__name__)


def load_raw_csv(path: str) -> pd.DataFrame:
    """
    Load a raw USGS CSV downloaded from data_download.py.

    Parameters
    ----------
    path : str
        Path to raw CSV file from USGS API.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by datetime with column 'discharge'.
        Missing values are dropped.
    """
    logger.info(f"Loading raw CSV from {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path, parse_dates=[0], index_col=0)

    # Find the discharge column
    if "discharge" not in df.columns:
        candidates = [c for c in df.columns if "discharge" in c.lower() or "value" in c.lower()]
        if candidates:
            df = df.rename(columns={candidates[0]: "discharge"})
            logger.info(f"Renamed column '{candidates[0]}' to 'discharge'")
        else:
            raise ValueError("Input CSV does not contain 'discharge' or obvious value column")

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    
    # Drop rows with missing discharge values
    initial_rows = len(df)
    df = df.dropna(subset=['discharge'])
    dropped = initial_rows - len(df)
    if dropped > 0:
        logger.info(f"Dropped {dropped} rows with missing discharge values")

    return df[["discharge"]]


def resample_daily(df: pd.DataFrame, how: str = "mean") -> pd.DataFrame:
    """
    Resample timeseries to daily frequency.

    Parameters
    ----------
    df : pd.DataFrame
        Input timeseries with datetime index and 'discharge' column.
    how : str
        Aggregation method for resampling (default 'mean').
        Options: 'mean', 'sum', 'max', 'min', etc.

    Returns
    -------
    pd.DataFrame
        Daily-resampled timeseries.
    """
    logger.info(f"Resampling to daily frequency using '{how}' aggregation")
    resampled = getattr(df.resample("D"), how)()
    logger.info(f"Shape after resampling: {resampled.shape}")
    return resampled


def create_lag_features(df: pd.DataFrame, lags: List[int]) -> pd.DataFrame:
    """
    Create lagged discharge features for use as predictors.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'discharge' column and datetime index.
    lags : List[int]
        List of lag days to create (e.g., [1, 2, 3, 7, 14, 30]).

    Returns
    -------
    pd.DataFrame
        DataFrame with original 'discharge' and lag feature columns.
        Rows with NaN lags are dropped.
    """
    logger.info(f"Creating lag features: {lags}")
    out = df.copy()
    
    for lag in lags:
        out[f"lag_{lag}"] = out["discharge"].shift(lag)
    
    initial_rows = len(out)
    out = out.dropna()
    dropped = initial_rows - len(out)
    logger.info(f"Dropped {dropped} rows due to NaN lags. Final shape: {out.shape}")
    
    return out


def train_val_test_split(
    df: pd.DataFrame, 
    train_end: str = "2016-12-31", 
    val_end: str = "2018-12-31"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame into train, validation, and test sets by date (time-based).

    Parameters
    ----------
    df : pd.DataFrame
        Full DataFrame with datetime index.
    train_end : str
        End date (inclusive) for train set (YYYY-MM-DD).
    val_end : str
        End date (inclusive) for validation set (YYYY-MM-DD).

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (train, val, test) DataFrames split by date.
    """
    logger.info(f"Splitting data: train until {train_end}, val until {val_end}, rest is test")
    
    train = df[:train_end]
    val = df[train_end:val_end].iloc[1:]  # Skip overlap on boundaries
    test = df[val_end:].iloc[1:]
    
    logger.info(f"Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")
    
    return train, val, test


def scale_datasets(
    train: pd.DataFrame, 
    val: pd.DataFrame, 
    test: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit a StandardScaler on train features and transform all splits.

    Parameters
    ----------
    train, val, test : pd.DataFrame
        Each should have 'discharge' column and lag_* columns.

    Returns
    -------
    Tuple
        (X_train, y_train, X_val, y_val, X_test, y_test, scaler)
        where X_* are scaled lag features and y_* are discharge targets.
    """
    logger.info("Scaling datasets with StandardScaler (fit on train)")
    
    feature_cols = sorted([c for c in train.columns if c.startswith("lag_")])
    logger.info(f"Features: {feature_cols}")
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_val = scaler.transform(val[feature_cols])
    X_test = scaler.transform(test[feature_cols])
    
    y_train = train["discharge"].values
    y_val = val["discharge"].values
    y_test = test["discharge"].values
    
    logger.info(f"Scaled shapes: X_train {X_train.shape}, X_val {X_val.shape}, X_test {X_test.shape}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test, scaler


def save_processed(df: pd.DataFrame, output_path: str) -> str:
    """
    Save processed DataFrame to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    output_path : str
        Path to save CSV (parent directory created if needed).

    Returns
    -------
    str
        The output path.
    """
    ensure_dir(os.path.dirname(output_path) or '.')
    df.to_csv(output_path)
    logger.info(f"Saved processed data to {output_path}")
    return output_path


def main():
    """CLI entry point for data preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare USGS streamflow data for neural network modeling"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw USGS CSV (from data_download.py)"
    )
    parser.add_argument(
        "--output",
        default=os.path.join("..", "data", "processed", "processed.csv"),
        help="Output path for processed CSV"
    )
    parser.add_argument(
        "--lags",
        default="1,2,3,7,14,30",
        help="Comma-separated lag days (default: 1,2,3,7,14,30)"
    )
    args = parser.parse_args()

    # Parse lags
    lags = [int(x.strip()) for x in args.lags.split(",")]

    # Load and process
    df = load_raw_csv(args.input)
    df = resample_daily(df, how="mean")
    df = create_lag_features(df, lags)
    
    # Save
    output_path = os.path.abspath(args.output)
    save_processed(df, output_path)
    
    logger.info("Data preparation complete!")


if __name__ == "__main__":
    main()
