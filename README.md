# Application of Artificial Neural Networks in Streamflow Forecasting

A complete machine learning pipeline for predicting daily river discharge using neural networks. This project compares Multi-Layer Perceptron (MLP) and LSTM architectures on USGS streamflow data.

## Overview

**Objective:** Forecast daily river discharge using historical streamflow data and neural networks.

**Data Source:** USGS Water Services API (United States Geological Survey)

**Models:** MLP and LSTM neural networks with lag features (1, 2, 3, 7, 14, 30 days)

**Metrics:** Mean Squared Error (MSE), RMSE, Mean Absolute Error (MAE), R² Score

**Key Result:** MLP achieved R² = 0.72 on test set (explains 72% of variance)

## Project Structure

```
├── src/
│   ├── data_download.py       # Download USGS data
│   ├── data_prep.py           # Preprocessing & lag features
│   ├── models.py              # MLP & LSTM builders
│   ├── train.py               # Training with callbacks
│   ├── evaluate.py            # Evaluation & visualization
│   └── utils.py               # Utilities (I/O, logging)
├── data/
│   ├── raw/                   # Downloaded USGS CSV
│   └── processed/             # Processed data with features
├── outputs/final/
│   ├── models/                # Trained .h5 models & scalers
│   └── evaluation/            # Plots & metrics JSON
├── notebooks/
│   └── streamflow_notebook.ipynb   # Interactive demo
├── requirements.txt
└── README.md
```

## Installation

**Requirements:** Python 3.9+

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Or macOS/Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**Key packages:** TensorFlow, Keras, pandas, numpy, scikit-learn, matplotlib, requests

## Running the Pipeline

Execute the complete pipeline in 5 steps:

### 1. Download Data
```bash
python src/data_download.py \
  --site 01646500 \
  --start 2010-01-01 \
  --end 2021-12-31 \
  --out data/raw/usgs_streamflow_data.csv
```
Downloads 12 years of daily streamflow (~4,400 records).

### 2. Preprocess Data
```bash
python src/data_prep.py \
  --input data/raw/usgs_streamflow_data.csv \
  --output data/processed/streamflow_processed.csv \
  --lags 1,2,3,7,14,30
```
Creates lag features and train/val/test splits (70/20/10). Final: 4,353 samples with 7 features.

### 3. Train MLP
```bash
python src/train.py \
  --processed data/processed/streamflow_processed.csv \
  --model mlp \
  --epochs 50 --batch 32 --patience 10 \
  --outdir outputs/final
```

### 4. Train LSTM
```bash
python src/train.py \
  --processed data/processed/streamflow_processed.csv \
  --model lstm \
  --epochs 50 --batch 32 --patience 10 \
  --outdir outputs/final
```

### 5. Evaluate Both Models
```bash
# MLP
python src/evaluate.py \
  --model outputs/final/models/best_mlp.h5 \
  --scaler outputs/final/models/scaler_mlp.pkl \
  --processed data/processed/streamflow_processed.csv \
  --model_type mlp --outdir outputs/final/evaluation

# LSTM
python src/evaluate.py \
  --model outputs/final/models/best_lstm.h5 \
  --scaler outputs/final/models/scaler_lstm.pkl \
  --processed data/processed/streamflow_processed.csv \
  --model_type lstm --outdir outputs/final/evaluation
```

## Results: MLP vs LSTM

| Metric | MLP | LSTM | Winner |
|--------|-----|------|--------|
| **MSE** | 66.7M | 208.3M | **MLP** ✅ |
| **RMSE** | 8,169 | 14,431 | **MLP** ✅ |
| **MAE** | 3,415 | 6,175 | **MLP** ✅ |
| **R² Score** | **0.7203** | 0.1271 | **MLP** ✅ |

### Key Findings

- **MLP outperformed LSTM** by a significant margin, achieving R² = 0.72 on the test set
- MLP explains 72% of the variance in streamflow; LSTM only explains 13%
- Simple lag features don't require long-term memory; MLP's simpler architecture is better suited
- MLP's MAE is 46% lower than LSTM (3,415 vs 6,175 cubic feet/second)

### Generated Artifacts

**Models:** `best_mlp.h5`, `best_lstm.h5`  
**Scalers:** `scaler_mlp.pkl`, `scaler_lstm.pkl`  
**Plots:** Time series predictions, scatter plots (actual vs predicted)  
**Metrics:** JSON files with MSE, RMSE, MAE, R²

## Data & Features

- **Time Range:** 2010–2021 (12 years, ~4,400 daily records)
- **Splits:** Train 70% (2010–2016), Validation 20% (2017–2018), Test 10% (2019–2021)
- **Lag Features:** Historical discharge from 1, 2, 3, 7, 14, and 30 days prior
- **Scaling:** StandardScaler fit on training set, applied to all splits

## Model Architecture

**MLP:**
- Input layer (6 features) → Dense(64, ReLU, Dropout 0.2) → Dense(32, ReLU, Dropout 0.2) → Output (1)
- Optimizer: Adam | Loss: MSE | Early stopping: patience=10

**LSTM:**
- Input (6 timesteps) → LSTM(64, tanh, Dropout 0.2) → Dense(32, ReLU) → Output (1)
- Optimizer: Adam | Loss: MSE | Early stopping: patience=10

## Future Work

1. **Multivariate Features:** Add precipitation, temperature, upstream discharge data
2. **Advanced Architectures:** Transformer, bidirectional LSTM, CNN-LSTM hybrids
3. **Uncertainty Quantification:** Quantile regression, Bayesian NNs
4. **Hyperparameter Tuning:** Bayesian optimization, grid search
5. **Deployment:** RESTful API (Flask/FastAPI), Docker containerization

## References

- USGS Water Data: https://waterservices.usgs.gov/
- TensorFlow & Keras: https://www.tensorflow.org/
- Time Series Forecasting: https://pytorch.org/tutorials/

---

**Additional Resources:**
- `one_page_writeup.md` – Executive summary
- `slides_outline.md` – Presentation outline
- `notebooks/streamflow_notebook.ipynb` – Interactive Jupyter demo
