import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from joblib import load as joblib_load
from binance.client import Client
from datetime import datetime, timedelta

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from tensorflow.keras.models import load_model

import config
from feature_engineering import create_features
from simulation_utils import run_trade_simulation

def fetch_binance_data(symbol, interval, start, end):
    client = Client()
    klines = client.get_historical_klines(symbol, interval, start, end)
    columns = ['open_time', 'Open', 'High', 'Low', 'Close', 'Volume']
    df = pd.DataFrame(klines, columns=columns + [''] * 6)[columns]
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col])
    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
    df.set_index('open_time', inplace=True)
    return df

def evaluate_on_period(model, scaler, period_name, start_date_str, end_date_str):
    print(f"\n--- Testing on '{period_name}' ---")
    
    start_date = datetime.strptime(start_date_str, '%d %b, %Y')
    start_date_with_warmup = start_date - timedelta(hours=config.STRESS_TEST_WARMUP_PERIOD)
    
    df = fetch_binance_data("BTCUSDT", Client.KLINE_INTERVAL_1HOUR, 
                            start_date_with_warmup.strftime('%d %b, %Y'), end_date_str)
    
    df_featured = create_features(df)
    
    feature_columns = scaler.get_feature_names_out()
    df_featured = df_featured.reindex(columns=feature_columns).dropna()
    
    # Isolate the actual test period after feature calculation
    df_test_period = df_featured.loc[start_date:]
    
    if len(df_test_period) < config.N_PAST_STEPS + 2:
        print(f"Not enough data for '{period_name}' after processing: {len(df_test_period)} rows.")
        return {'pnl': 0, 'trades': 0}
        
    scaled_data = scaler.transform(df_test_period)
    
    X = np.array([scaled_data[i - config.N_PAST_STEPS:i, :] for i in range(config.N_PAST_STEPS, len(scaled_data))])
    
    if len(X) < 2:
        return {'pnl': 0, 'trades': 0}

    CLOSE_INDEX = np.where(feature_columns == 'Close')[0][0]
    HIGH_INDEX = np.where(feature_columns == 'High')[0][0]
    LOW_INDEX = np.where(feature_columns == 'Low')[0][0]
    ATR_VALUE_INDEX = np.where(feature_columns == 'ATR_14_value')[0][0]

    total_pnl, total_trades = 0, 0
    
    for i in tqdm(range(len(X) - 1), desc=f"Simulating {period_name}"):
        current_X_sequence = X[i].reshape(1, config.N_PAST_STEPS, X.shape[2])
        probabilities = model(current_X_sequence, training=False).numpy()[0]
        
        df_index = i + config.N_PAST_STEPS
        current_close = df_test_period.iloc[df_index]['Close']
        current_atr = df_test_period.iloc[df_index]['ATR_14_value']
        
        next_candle_ohlc = {
            'Close': df_test_period.iloc[df_index + 1]['Close'],
            'High': df_test_period.iloc[df_index + 1]['High'],
            'Low': df_test_period.iloc[df_index + 1]['Low']
        }
        
        pnl = run_trade_simulation(probabilities, current_close, current_atr, next_candle_ohlc)
        if pnl != 0:
            total_pnl += pnl
            total_trades += 1
            
    return {'pnl': total_pnl, 'trades': total_trades}

if __name__ == '__main__':
    if not os.path.exists(config.SCALER_PATH) or not os.path.exists(config.WINNER_MODEL_PATH):
        print(f"Error: Missing required files. Ensure scaler and winner model exist.")
        exit()
        
    scaler = joblib_load(config.SCALER_PATH)
    model = load_model(config.WINNER_MODEL_PATH, compile=False)
    all_results = {}

    for period_name, (start, end) in config.STRESS_PERIODS.items():
        result = evaluate_on_period(model, scaler, period_name, start, end)
        all_results[period_name] = result

    print("\n\n--- STRESS TEST RESULTS ---")
    print("-" * 50)
    total_pnl_all_periods = 0
    for period_name, result in all_results.items():
        total_pnl_all_periods += result['pnl']
        color = '\033[92m' if result['pnl'] > 0 else ('\033[91m' if result['pnl'] < 0 else '\033[0m')
        pnl_str = f"${result['pnl']:>10,.2f}"
        print(f"  {period_name:<25} | PnL: {color}{pnl_str}\033[0m | Trades: {result['trades']}")
    print("-" * 50)
    total_color = '\033[92m' if total_pnl_all_periods > 0 else ('\033[91m' if total_pnl_all_periods < 0 else '\033[0m')
    print(f"  {'TOTAL PNL':<25} | {total_color}${total_pnl_all_periods:,.2f}\033[0m")
    print("-" * 50)
