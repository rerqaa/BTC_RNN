import pandas as pd
import numpy as np
import os
import shutil
from tqdm import tqdm
import warnings

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import tensorflow as tf
from tensorflow.keras.models import load_model
from joblib import load as joblib_load

import config
from simulation_utils import run_trade_simulation

warnings.filterwarnings('ignore')

print("[INFO] Loading hold-out test data for the Battle Royale...")
scaler = joblib_load(config.SCALER_PATH)
with np.load(config.DATA_PATH, allow_pickle=True) as data:
    X_battle = data['X_test']
    feature_columns = data['feature_columns']

CLOSE_INDEX = np.where(feature_columns == 'Close')[0][0]
HIGH_INDEX = np.where(feature_columns == 'High')[0][0]
LOW_INDEX = np.where(feature_columns == 'Low')[0][0]
ATR_VALUE_INDEX = np.where(feature_columns == 'ATR_14_value')[0][0]

print(f"[INFO] Battle will run on {len(X_battle)} hours of unseen data.")

if __name__ == '__main__':
    model_files = [f for f in os.listdir(config.MODELS_FOR_BATTLE_DIR) if f.endswith('.keras')]
    if not model_files:
        print("No models found in 'models_for_battle' directory. Exiting.")
        exit()

    print(f"1. Loading {len(model_files)} models into memory...")
    models = {
        fname: load_model(os.path.join(config.MODELS_FOR_BATTLE_DIR, fname), compile=False)
        for fname in tqdm(model_files)
    }
    battle_results = {name: {'pnl': 0.0, 'trades': 0} for name in models.keys()}

    print("\n2. Starting 'Battle Royale' simulation (sequentially)...")
    for i in tqdm(range(len(X_battle) - 1), desc="Simulating hour by hour"):
        current_X_sequence = X_battle[i].reshape(1, config.N_PAST_STEPS, X_battle.shape[2])
        
        unscaled_last_step = scaler.inverse_transform(X_battle[i][-1].reshape(1, -1))[0]
        current_close = unscaled_last_step[CLOSE_INDEX]
        current_atr = unscaled_last_step[ATR_VALUE_INDEX]
        
        unscaled_next_step = scaler.inverse_transform(X_battle[i+1][-1].reshape(1, -1))[0]
        next_candle_ohlc = {
            'Close': unscaled_next_step[CLOSE_INDEX],
            'High': unscaled_next_step[HIGH_INDEX],
            'Low': unscaled_next_step[LOW_INDEX]
        }
        
        for model_name, model in models.items():
            probabilities = model(current_X_sequence, training=False).numpy()[0]
            pnl = run_trade_simulation(probabilities, current_close, current_atr, next_candle_ohlc)
            if pnl != 0:
                battle_results[model_name]['pnl'] += pnl
                battle_results[model_name]['trades'] += 1

    print("\n3. 'Battle Royale' Results:")
    sorted_results = sorted(battle_results.items(), key=lambda item: item[1]['pnl'], reverse=True)
    
    print("-" * 60)
    print(f"{'Rank':<5} | {'Model':<30} | {'Final PnL (USDT)':<20} | {'Trades'}")
    print("-" * 60)
    for rank, (model_name, result) in enumerate(sorted_results, 1):
        pnl_str = f"${result['pnl']:>9,.2f}"
        color = '\033[92m' if result['pnl'] > 0 else ('\033[91m' if result['pnl'] < 0 else '\033[0m')
        print(f"{rank:<5} | {model_name:<30} | {color}{pnl_str:<20}\033[0m | {result['trades']}")
    print("-" * 60)

    if sorted_results:
        winner_name, winner_data = sorted_results[0]
        print(f"\n[WINNER] Model '{winner_name}' with PnL = ${winner_data['pnl']:,.2f}!")
        winner_path_source = os.path.join(config.MODELS_FOR_BATTLE_DIR, winner_name)
        shutil.copy(winner_path_source, config.WINNER_MODEL_PATH)
        print(f"The winning model has been copied to: '{config.WINNER_MODEL_PATH}'")
