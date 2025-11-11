"""
Utility functions for model/scaler management, seeding, and logging.

This module provides helper functions to:
- Save and load Keras models and scikit-learn scalers
- Set random seeds for reproducibility
- Ensure output directories exist
- Set up a simple logger for pipeline runs
"""

import os
import logging
import numpy as np
import pickle


def set_random_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility across numpy, TensorFlow, and Python.

    Parameters
    ----------
    seed : int
        Random seed value (default 42).
    """
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def ensure_dir(path: str) -> str:
    """
    Create directory if it does not exist.

    Parameters
    ----------
    path : str
        Path to directory.

    Returns
    -------
    str
        The directory path (created if needed).
    """
    os.makedirs(path, exist_ok=True)
    return path


def save_model(model, output_path: str) -> str:
    """
    Save a Keras model to disk using SavedModel format.

    Parameters
    ----------
    model : keras.Model
        Compiled Keras model instance.
    output_path : str
        Path to save model (directory will be created if needed).

    Returns
    -------
    str
        Path where model was saved.
    """
    ensure_dir(os.path.dirname(output_path) or '.')
    model.save(output_path)
    return output_path


def load_model(model_path: str):
    """
    Load a Keras model from disk.

    Parameters
    ----------
    model_path : str
        Path to saved model directory or .h5 file.

    Returns
    -------
    keras.Model
        Loaded Keras model instance.
    """
    # Late import to avoid circular dependency
    try:
        from tensorflow.keras.models import load_model as keras_load_model
    except (ImportError, ModuleNotFoundError):
        from keras.models import load_model as keras_load_model
    
    # Load with custom_objects to handle metric deserialization
    custom_objects = {
        'mse': 'mse',
        'mae': 'mae'
    }
    
    try:
        return keras_load_model(model_path, custom_objects=custom_objects)
    except Exception:
        # Fallback: load without custom objects
        return keras_load_model(model_path)


def save_scaler(scaler, output_path: str) -> str:
    """
    Save a scikit-learn scaler using pickle.

    Parameters
    ----------
    scaler : sklearn.preprocessing.StandardScaler or similar
        Fitted scaler object.
    output_path : str
        Path to save scaler pickle file (directory will be created if needed).

    Returns
    -------
    str
        Path where scaler was saved.
    """
    ensure_dir(os.path.dirname(output_path) or '.')
    with open(output_path, 'wb') as f:
        pickle.dump(scaler, f)
    return output_path


def load_scaler(scaler_path: str):
    """
    Load a scikit-learn scaler from pickle file.

    Parameters
    ----------
    scaler_path : str
        Path to saved scaler pickle file.

    Returns
    -------
    sklearn scaler object
        Fitted scaler instance (typically StandardScaler).
    """
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return scaler


def setup_logger(name: str, log_file: str = None) -> logging.Logger:
    """
    Set up a simple logger for pipeline execution.

    Parameters
    ----------
    name : str
        Logger name (typically __name__).
    log_file : str, optional
        Path to log file. If None, logs only to console.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # File handler (if requested)
    if log_file:
        ensure_dir(os.path.dirname(log_file) or '.')
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_fmt)
        logger.addHandler(file_handler)

    return logger


if __name__ == '__main__':
    # Quick test
    logger = setup_logger(__name__)
    logger.info("Utils module test: directories and logger working.")
    ensure_dir("../outputs/test")
    logger.info("Test directory created.")
