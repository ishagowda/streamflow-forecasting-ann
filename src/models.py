"""
Keras model definitions for MLP and LSTM streamflow forecasting.

This module provides factory functions to build and compile neural network
models suitable for daily discharge prediction.
"""

from typing import Tuple

# Try importing from keras directly first
try:
    from keras.models import Sequential
    from keras.layers import Dense, Dropout, LSTM, InputLayer
    from keras.optimizers import Adam
except ImportError:
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, LSTM, InputLayer
        from tensorflow.keras.optimizers import Adam
    except ImportError:
        # Fallback
        import sys
        print("Error: Could not import Keras or TensorFlow.Keras", file=sys.stderr)
        raise


def build_mlp(
    input_dim: int,
    hidden_units: Tuple[int, ...] = (64, 32),
    lr: float = 1e-3
):
    """
    Build and compile a Multi-Layer Perceptron for discharge regression.

    Architecture:
    - InputLayer with input_dim features
    - Dense hidden layers with ReLU activation and dropout (0.2)
    - Output layer with linear activation (for regression)

    Parameters
    ----------
    input_dim : int
        Number of input features (lag dimensions).
    hidden_units : Tuple[int, ...]
        Sizes of hidden dense layers (default: (64, 32)).
    lr : float
        Learning rate for Adam optimizer (default: 1e-3).

    Returns
    -------
    keras.Model
        Compiled MLP model with MSE loss and MAE metric.

    Example
    -------
    >>> model = build_mlp(input_dim=6, hidden_units=(64, 32))
    >>> model.summary()
    """
    # Late import to avoid issues during module initialization
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, InputLayer
        from tensorflow.keras.optimizers import Adam
    except (ImportError, ModuleNotFoundError):
        from keras.models import Sequential
        from keras.layers import Dense, Dropout, InputLayer
        from keras.optimizers import Adam
    
    model = Sequential()
    model.add(InputLayer(input_shape=(input_dim,)))

    # Hidden layers with dropout regularization
    for units in hidden_units:
        model.add(Dense(units, activation="relu"))
        model.add(Dropout(0.2))

    # Output layer
    model.add(Dense(1, activation="linear"))

    # Compile with Adam optimizer
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"]
    )

    return model


def build_lstm(
    timesteps: int,
    features: int = 1,
    lstm_units: Tuple[int, ...] = (64, 32),
    lr: float = 1e-3
):
    """
    Build and compile an LSTM network for sequence-to-one discharge forecasting.

    Architecture:
    - InputLayer with shape (timesteps, features)
    - LSTM layer with tanh activation
    - Optional dense layers with ReLU and dropout
    - Output layer with linear activation (for regression)

    The LSTM captures temporal dependencies in the lag-feature sequences.

    Parameters
    ----------
    timesteps : int
        Sequence length (number of lag features).
    features : int
        Number of features per timestep (default: 1 for univariate discharge).
    lstm_units : Tuple[int, ...]
        Sizes of LSTM and subsequent dense layers (default: (64, 32)).
    lr : float
        Learning rate for Adam optimizer (default: 1e-3).

    Returns
    -------
    keras.Model
        Compiled LSTM model with MSE loss and MAE metric.

    Example
    -------
    >>> model = build_lstm(timesteps=6, features=1)
    >>> model.summary()
    """
    # Late import to avoid issues during module initialization
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, LSTM, InputLayer
        from tensorflow.keras.optimizers import Adam
    except (ImportError, ModuleNotFoundError):
        from keras.models import Sequential
        from keras.layers import Dense, Dropout, LSTM, InputLayer
        from keras.optimizers import Adam
    
    model = Sequential()

    # Input and LSTM layer
    model.add(InputLayer(input_shape=(timesteps, features)))
    model.add(LSTM(lstm_units[0], activation="tanh"))

    # Dense layers after LSTM
    if len(lstm_units) > 1:
        for units in lstm_units[1:]:
            model.add(Dense(units, activation="relu"))
            model.add(Dropout(0.2))

    # Output layer
    model.add(Dense(1, activation="linear"))

    # Compile with Adam optimizer
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"]
    )

    return model


if __name__ == "__main__":
    """Quick smoke test of model builders."""
    print("Building MLP model...")
    mlp = build_mlp(input_dim=6)
    print(mlp.summary())

    print("\nBuilding LSTM model...")
    lstm = build_lstm(timesteps=6, features=1)
    print(lstm.summary())
    mlp = build_mlp(6)
    lstm = build_lstm(timesteps=6)
    print(mlp.summary())
    print(lstm.summary())
