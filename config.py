import os

# --- DIRECTORIES ---
# Base directory for all project data and models.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'prepared_data')
MODELS_FOR_BATTLE_DIR = os.path.join(BASE_DIR, 'models_for_battle')
CHARTS_DIR = os.path.join(BASE_DIR, 'all_training_charts')
TRAINING_CHARTS_DIR = os.path.join(BASE_DIR, 'training_charts')

# --- FILE PATHS ---
# Key file paths used across the pipeline.
DATA_PATH = os.path.join(DATA_DIR, 'btc_hourly_data.npz')
SCALER_PATH = os.path.join(DATA_DIR, 'scaler.joblib')
BEST_MODEL_PATH = os.path.join(BASE_DIR, 'best_model.keras')
WINNER_MODEL_PATH = os.path.join(BASE_DIR, 'BATTLE_ROYALE_WINNER.keras')

# --- DATA PREPARATION ---
# Settings for fetching and processing data from Binance.
API_SYMBOL = 'BTCUSDT'
API_INTERVAL = '1h'
API_START_DATE = "1 Jan, 2020"
API_END_DATE = "20 Oct, 2025" # A future date to get all available data

# --- FEATURE ENGINEERING & MODEL ---
# Parameters defining the model's input shape and data structure.
N_PAST_STEPS = 24          # How many past hours of data the model sees.
N_FUTURE_HORIZON = 3       # How many hours into the future to look for a trend.
TARGET_TP_MULTIPLIER = 2.0 # ATR multiplier for defining an 'UP' trend.
TARGET_SL_MULTIPLIER = 1.5 # ATR multiplier for defining a 'DOWN' trend.

# --- DATA SPLITTING ---
# Proportions for splitting the dataset.
TRAIN_PCT = 0.70
VALIDATION_PCT = 0.15
# TEST_PCT is the remainder (0.15)

# --- MODEL HYPERPARAMETERS (from Optuna) ---
# These are the best parameters found during hyperparameter optimization.
BEST_MODEL_PARAMS = {
    'n_layers': 3,
    'learning_rate': 3.496469121539254e-05,
    'batch_size': 32,
    'gru_units_layer_0': 192,
    'dropout_layer_0': 0.4964749947976804,
    'gru_units_layer_1': 192,
    'dropout_layer_1': 0.4203030439696026,
    'gru_units_layer_2': 192,
    'dropout_layer_2': 0.2686351564424248
}

# --- TRAINING ---
# Settings for the training process.
EPOCHS = 150
EARLY_STOPPING_PATIENCE = 15
REDUCE_LR_PATIENCE = 5
NUM_MODELS_TO_TRAIN = 10 # For train_many.py

# --- HYPERPARAMETER OPTIMIZATION (Optuna) ---
# Settings for the optimization script.
N_TRIALS = 100 # Reduced for faster example runs; increase for thorough search.
MAX_EPOCHS_PER_TRIAL = 40
OPTUNA_EARLY_STOPPING_PATIENCE = 7
TRAINING_SUBSET_SIZE = 25000
VALIDATION_SUBSET_SIZE = 4000

# --- SIMULATION & TRADING LOGIC ---
# Parameters for backtesting and the live trading simulation logic.
SIMULATION_PARAMS = {
    'confidence_threshold': 0.5937997491693385,
    'sl_atr_multiplier': 1.3627330364933234,
    'tp_atr_multiplier': 2.1635067889376556,
}
BANKROLL = 1000
RISK_PERCENT = 2
TAKER_FEE = 0.0004

# --- STRESS TESTING ---
# Periods of high volatility or specific market conditions for testing model robustness.
STRESS_TEST_WARMUP_PERIOD = 250 # Hours of data before the test period to warm up indicators.
STRESS_PERIODS = {
    "COVID_Crash_2020": ("1 Mar, 2020", "20 Mar, 2020"),
    "Bull_Run_Peak_2021": ("1 Nov, 2021", "20 Nov, 2021"),
    "Sideways_Summer_2022": ("15 Jun, 2022", "15 Jul, 2022"),
    "FTX_Collapse_2022": ("5 Nov, 2022", "25 Nov, 2022"),
    "Recent_Volatility_2024": ("1 Feb, 2024", "1 Mar, 2024"),
}
