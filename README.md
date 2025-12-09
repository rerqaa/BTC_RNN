# BTC_RNN: Bitcoin Price Prediction & Trading System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

**BTC_RNN** is a comprehensive deep learning project designed to predict Bitcoin (BTC/USDT) price movements using Recurrent Neural Networks (GRU). Beyond simple prediction, it includes a full ecosystem for data acquisition, feature engineering, hyperparameter optimization, rigorous backtesting, and a real-time trading dashboard.

The system combines financial technical analysis with modern machine learning techniques to create an end-to-end algorithmic trading pipeline.

## Features

*   **Learning Core**: Utilizes a **Gated Recurrent Unit (GRU)** network, optimized for time-series data to capture temporal dependencies in price action.
*   **Feature Engineering**: Automatically generates technical indicators including RSI, MACD, Bollinger Bands, ATR, ADX, and custom EMA distances using `pandas_ta`.
*   **Data Pipeline**: Fetches historical data directly from the **Binance API**, handles cleaning, normalization (StandardScaler), and sequence creation.
*   **Hyperparameter Optimization**: Integrated with **Optuna** to automatically find the best model architecture (layers, units, dropout rates) and training parameters.
*   **"Battle Royale" Backtesting**: A unique simulation framework that pits multiple trained models against each other on unseen data to select the most profitable "Champion" model.
*   **Stress Testing**: Validates model performance during specific historical market events (e.g., COVID Crash 2020, Bull Run Peak 2021) to ensure robustness.
*   **Interactive Dashboard**: A **Tkinter-based GUI** for real-time market monitoring, signal generation, and position sizing/risk management calculations.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/BTC_RNN.git
    cd BTC_RNN
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    pip install -r requirements.txt
    ```
    *Note: If you have a GPU, ensure you have the correct CUDA/cuDNN drivers installed for TensorFlow.*

## Project Structure

*   **`prepare_data.py`**: Fetches raw data from Binance, calculates features, and saves processed datasets.
*   **`train.py`**: Trains a single GRU model using the best-known hyperparameters.
*   **`train_many.py`**: Trains multiple models with slight variations to create a pool for the "Battle Royale".
*   **`optimize_hyperparams.py`**: Runs an Optuna study to discover optimal model parameters.
*   **`battle_royale.py`**: Simulates trading for all trained models on a hold-out test set to find the winner.
*   **`stress_test.py`**: Tests the winning model on specific high-volatility historical periods.
*   **`chart_app.py`**: The graphical user interface for live usage.
*   **`config.py`**: Central configuration file for all paths, constants, and trading parameters.
*   **`model.py`**: Defines the Keras GRU model architecture.

## Usage Pipeline

### 1. Data Preparation
Fetch the latest data and prepare it for training.
```bash
python prepare_data.py
```
*This will create a `prepared_data` directory with the processed `.npz` files and scaler.*

### 2. Training
You can train a single model or multiple models for competition.

**Train a single best model:**
```bash
python train.py
```

**Train a pool of models (Recommended):**
```bash
python train_many.py
```

### 3. Evaluation (Battle Royale)
Run the simulation to see which model performs best on unseen data.
```bash
python battle_royale.py
```
*The winner will be saved as `BATTLE_ROYALE_WINNER.keras`.*

### 4. Stress Testing
Verify the winner's performance during historical crashes and pumps.
```bash
python stress_test.py
```

### 5. Live Dashboard
Launch the desktop application for real-time signals.
```bash
python chart_app.py
```
*   **Get Signal**: Fetches live data and uses the active model to predict LONG/SHORT/FLAT.
*   **Risk Calculator**: Enter your bankroll and risk % to get exact position size and leverage recommendations based on ATR-based Stop Loss.

## Strategy Details

*   **Input**: 24 hours of lookback (OHLCV + Indicators).
*   **Target**: Classification (UP, DOWN, FLAT).
    *   **UP**: Price hits Take Profit (2.0x ATR) before Stop Loss.
    *   **DOWN**: Price hits Take Profit (2.0x ATR) downside before Stop Loss.
    *   **FLAT**: Neither target is hit within the forecast horizon (3 hours).
*   **Risk Management**:
    *   **Stop Loss**: Dynamic, based on 1.5x ATR (Average True Range).
    *   **Take Profit**: Dynamic, based on 2.0x ATR.

## ⚠️ Disclaimer

This software is for educational purposes only. Do not risk money you cannot afford to lose. The authors are not responsible for any financial losses incurred from using this software.