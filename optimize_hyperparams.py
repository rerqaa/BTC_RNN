import optuna
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Input
import numpy as np
from joblib import load
from optuna.integration import TFKerasPruningCallback
from sklearn.utils import class_weight

import config
from simulation_utils import run_trade_simulation, calculate_sortino_ratio

# Configure GPU and mixed precision
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        print(f"[OK] GPU configured: {gpus[0].name}")
    except RuntimeError as e: print(e)
else: print("[WARNING] GPU not found.")

print("Loading data for optimization...")
with np.load(config.DATA_PATH, allow_pickle=True) as data:
    X_train_full = data['X_train']
    y_train_full = data['y_train']
    X_val_full = data['X_val']
    y_val_full = data['y_val']
    feature_columns = data['feature_columns']
scaler = load(config.SCALER_PATH)

# Prepare a fixed validation subset ONCE to ensure fair comparison between trials.
print(f"Preparing a fixed validation subset of {config.VALIDATION_SUBSET_SIZE} samples...")
val_indices = np.arange(0, config.VALIDATION_SUBSET_SIZE)
X_val_subset = X_val_full[val_indices]

unscaled_last_steps_val = np.array([scaler.inverse_transform(X_val_subset[i, -1, :].reshape(1, -1))[0] for i in range(len(X_val_subset))])
current_closes_unscaled = unscaled_last_steps_val[:, 0]
ATR_VALUE_INDEX = np.where(feature_columns == 'ATR_14_value')[0][0]
current_atr_unscaled = unscaled_last_steps_val[:, ATR_VALUE_INDEX]

real_next_steps_scaled = X_val_full[val_indices + 1, -1, :]
real_ohlc_val = scaler.inverse_transform(real_next_steps_scaled)
next_candle_ohlcs = [{'Close': real_ohlc_val[i, 0], 'High': real_ohlc_val[i, 1], 'Low': real_ohlc_val[i, 2]} for i in range(len(real_ohlc_val))]

tf.get_logger().setLevel('ERROR')

def calculate_profit_factor(trade_pnls: list) -> float:
    pnls = np.array(trade_pnls)
    gross_profit = np.sum(pnls[pnls > 0])
    gross_loss = np.abs(np.sum(pnls[pnls < 0]))
    return 100.0 if gross_loss == 0 else gross_profit / gross_loss

def objective(trial):
    print(f"\n--- Starting Trial {trial.number} ---")
    tf.keras.backend.clear_session()
    
    train_indices = np.random.choice(len(X_train_full), config.TRAINING_SUBSET_SIZE, replace=False)
    X_train, y_train = X_train_full[train_indices], y_train_full[train_indices]

    n_layers = trial.suggest_int('n_layers', 1, 3)
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    
    sim_params = {
        'confidence_threshold': trial.suggest_float('confidence_threshold', 0.45, 0.85),
        'sl_atr_multiplier': trial.suggest_float('sl_atr_multiplier', 1.0, 3.0),
        'tp_atr_multiplier': trial.suggest_float('tp_atr_multiplier', 1.5, 5.0)
    }
    
    if sim_params['tp_atr_multiplier'] <= sim_params['sl_atr_multiplier']:
        raise optuna.exceptions.TrialPruned("TP multiplier must be greater than SL multiplier.")

    input_shape = (X_train.shape[1], X_train.shape[2])
    model = Sequential([Input(shape=input_shape)])
    for i in range(n_layers):
        units = trial.suggest_categorical(f'gru_units_layer_{i}', [32, 64, 128, 192])
        dropout = trial.suggest_float(f'dropout_layer_{i}', 0.1, 0.5)
        model.add(GRU(units=units, return_sequences=(i < n_layers - 1)))
        model.add(Dropout(dropout))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(3, activation='softmax'))
    
    optimizer = tf.keras.mixed_precision.LossScaleOptimizer(AdamW(learning_rate=learning_rate))
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    
    y_train_labels = np.argmax(y_train, axis=1)
    class_weights_values = class_weight.compute_class_weight('balanced', classes=np.unique(y_train_labels), y=y_train_labels)
    class_weights = {i: w for i, w in enumerate(class_weights_values)}

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=config.OPTUNA_EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        TFKerasPruningCallback(trial, 'val_loss')
    ]
    
    model.fit(X_train, y_train, epochs=config.MAX_EPOCHS_PER_TRIAL, batch_size=batch_size,
              validation_data=(X_val_full, y_val_full), callbacks=callbacks,
              class_weight=class_weights, verbose=0)
    
    print("Training complete. Running backtest simulation...")
    predicted_probabilities = model.predict(X_val_subset, verbose=0).astype('float32')
    
    trade_pnls = [
        run_trade_simulation(predicted_probabilities[i], current_closes_unscaled[i], current_atr_unscaled[i], next_candle_ohlcs[i], params=sim_params)
        for i in range(len(predicted_probabilities) - 1)
    ]
    trade_pnls = [pnl for pnl in trade_pnls if pnl != 0]
            
    MIN_TRADES = 20
    if len(trade_pnls) < MIN_TRADES:
        print(f"Trial disqualified. Too few trades: {len(trade_pnls)} < {MIN_TRADES}.")
        return -1000.0

    total_pnl = np.sum(trade_pnls)
    sortino_ratio = calculate_sortino_ratio(trade_pnls)
    profit_factor = calculate_profit_factor(trade_pnls)
    
    score = sortino_ratio if sortino_ratio > 0.1 else sortino_ratio - 100
    if profit_factor < 1.2: score *= (0.5 + 0.5 * (profit_factor / 1.2))
    score += (total_pnl / config.BANKROLL) * 0.05
    
    print(f"Trial {trial.number} finished. Trades: {len(trade_pnls)}, PnL=${total_pnl:,.2f}, Sortino={sortino_ratio:.3f} ==> SCORE: {score:.4f}")
    return score

if __name__ == '__main__':
    pruner = optuna.pruners.MedianPruner(n_startup_trials=7, n_warmup_steps=4, interval_steps=1)
    study = optuna.create_study(direction='maximize', pruner=pruner)
    study.optimize(objective, n_trials=config.N_TRIALS)
    
    print("\n\n--- Optimization Finished ---")
    best_trial = study.best_trial
    print(f"Best trial value (Max Score): {best_trial.value:,.4f}")
    print("Best Hyperparameters:")
    for key, value in best_trial.params.items(): print(f"    {key}: {value}")
