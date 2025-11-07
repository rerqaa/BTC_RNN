import pandas as pd
import numpy as np
from binance.client import Client
from sklearn.preprocessing import StandardScaler
import warnings
import os
from joblib import dump
from tqdm import tqdm

import config
from feature_engineering import create_features
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings('ignore')

def fetch_binance_data(symbol, interval, start, end):
    print(f"Fetching data for {symbol} from {start} to {end}...")
    client = Client()
    klines = client.get_historical_klines(symbol, interval, start, end)
    print(f"Fetched {len(klines)} hourly candles.")
    
    columns = ['open_time', 'Open', 'High', 'Low', 'Close', 'Volume']
    df = pd.DataFrame(klines, columns=columns + [''] * 6)
    df = df[columns]
    
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col])
    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
    df.set_index('open_time', inplace=True)
    return df

def add_classification_target(df: pd.DataFrame) -> pd.DataFrame:
    print("Creating classification target variable...")
    df = df.copy()
    targets = []
    
    for i in tqdm(range(len(df) - config.N_FUTURE_HORIZON)):
        current_close = df['Close'].iloc[i]
        current_atr = df['ATR_14_value'].iloc[i]
        
        future_window = df.iloc[i+1 : i+1+config.N_FUTURE_HORIZON]
        max_high_future = future_window['High'].max()
        min_low_future = future_window['Low'].min()
        
        if max_high_future > current_close + (current_atr * config.TARGET_TP_MULTIPLIER):
            targets.append(2) # UP
        elif min_low_future < current_close - (current_atr * config.TARGET_SL_MULTIPLIER):
            targets.append(0) # DOWN
        else:
            targets.append(1) # FLAT
            
    targets.extend([np.nan] * config.N_FUTURE_HORIZON)
    df['target_class'] = targets
    df.dropna(subset=['target_class'], inplace=True)
    df['target_class'] = df['target_class'].astype(int)
    
    class_dist = df['target_class'].value_counts(normalize=True)
    print("Class distribution:")
    print(f"  DOWN (0): {class_dist.get(0, 0):.2%}")
    print(f"  FLAT (1): {class_dist.get(1, 0):.2%}")
    print(f"  UP   (2): {class_dist.get(2, 0):.2%}")
    
    return df

def create_sequences(features_data, target_data, n_past):
    X, y = [], []
    for i in range(n_past, len(features_data)):
        X.append(features_data[i - n_past:i, :])
        y.append(target_data[i])
    X, y = np.array(X), np.array(y)
    return X, to_categorical(y, num_classes=3)

def prepare_and_split_data(df, n_past):
    print("Normalizing data and creating sequences...")
    
    feature_columns = [
        'Close', 'High', 'Low', 'Open', 'Volume', 'RSI_14', 
        'distance_from_ema_20_pct', 'distance_from_ema_50_pct',
        'ATR_14_pct', 'ATR_14_value', 'ADX_14', 'BBW_20_pct', 
        'ema_200_slope_pct', 'volume_ratio_sma50', 'hour_sin', 
        'hour_cos', 'day_sin', 'day_cos'
    ]
    
    df_features = df[feature_columns]
    df_target = df['target_class']

    train_len = int(len(df_features) * config.TRAIN_PCT)
    val_len = int(len(df_features) * config.VALIDATION_PCT)
    
    df_train_feat = df_features[:train_len]
    df_val_feat = df_features[train_len : train_len + val_len]
    df_test_feat = df_features[train_len + val_len:]
    
    df_train_target = df_target[:train_len]
    df_val_target = df_target[train_len : train_len + val_len]
    df_test_target = df_target[train_len + val_len:]

    scaler = StandardScaler()
    scaler.fit(df_train_feat)

    X_train, y_train = create_sequences(scaler.transform(df_train_feat), df_train_target.values, n_past)
    X_val, y_val = create_sequences(scaler.transform(df_val_feat), df_val_target.values, n_past)
    X_test, y_test = create_sequences(scaler.transform(df_test_feat), df_test_target.values, n_past)
    
    print(f"Train set: X={X_train.shape}, y={y_train.shape}")
    print(f"Validation set: X={X_val.shape}, y={y_val.shape}")
    print(f"Test set: X={X_test.shape}, y={y_test.shape}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_columns

if __name__ == '__main__':
    btc_df = fetch_binance_data(config.API_SYMBOL, config.API_INTERVAL, config.API_START_DATE, config.API_END_DATE)
    
    btc_df_featured = create_features(btc_df)
    btc_df_classified = add_classification_target(btc_df_featured)
    
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_columns = prepare_and_split_data(
        btc_df_classified, config.N_PAST_STEPS
    )
    
    os.makedirs(config.DATA_DIR, exist_ok=True)
    print(f"\nSaving data to '{config.DATA_DIR}'...")

    np.savez_compressed(config.DATA_PATH, 
                        X_train=X_train, y_train=y_train, 
                        X_val=X_val, y_val=y_val,
                        X_test=X_test, y_test=y_test,
                        feature_columns=np.array(feature_columns))

    dump(scaler, config.SCALER_PATH)
    
    print("Data and scaler saved successfully.")
