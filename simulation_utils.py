import numpy as np
import numba
import config

@numba.jit(nopython=True)
def _run_trade_simulation_numba(predicted_probabilities, current_close, current_atr, next_candle_ohlc_tuple,
                                confidence_threshold, sl_atr_multiplier, tp_atr_multiplier,
                                bankroll, risk_percent, taker_fee):
    
    confidence = np.max(predicted_probabilities)
    predicted_class = np.argmax(predicted_probabilities)
    
    if predicted_class == 1 or confidence < confidence_threshold: # 1 = FLAT
        return 0.0

    next_close, next_high, next_low = next_candle_ohlc_tuple
    
    if predicted_class == 2: # UP
        direction_is_long = True
        stop_loss = current_close - (current_atr * sl_atr_multiplier)
        take_profit = current_close + (current_atr * tp_atr_multiplier)
    else: # DOWN
        direction_is_long = False
        stop_loss = current_close + (current_atr * sl_atr_multiplier)
        take_profit = current_close - (current_atr * tp_atr_multiplier)

    sl_distance_usd = abs(current_close - stop_loss)
    if sl_distance_usd < 0.01: 
        return 0.0
        
    risk_amount_usdt = bankroll * (risk_percent / 100)
    quantity_btc = risk_amount_usdt / sl_distance_usd
    position_size_usdt_entry = quantity_btc * current_close
    opening_fee = position_size_usdt_entry * taker_fee
    
    exit_price = 0.0
    if direction_is_long:
        if next_low <= stop_loss: exit_price = stop_loss
        elif next_high >= take_profit: exit_price = take_profit
        else: exit_price = next_close
    else: # SHORT
        if next_high >= stop_loss: exit_price = stop_loss
        elif next_low <= take_profit: exit_price = take_profit
        else: exit_price = next_close
        
    gross_pnl = (exit_price - current_close) * quantity_btc if direction_is_long else (current_close - exit_price) * quantity_btc
        
    position_size_usdt_exit = quantity_btc * exit_price
    closing_fee = position_size_usdt_exit * taker_fee
    
    return gross_pnl - opening_fee - closing_fee

def run_trade_simulation(predicted_probabilities, current_close, current_atr, next_candle_ohlc,
                         params=config.SIMULATION_PARAMS):
    """
    Wrapper for the Numba-compiled simulation function.
    """
    next_candle_tuple = (next_candle_ohlc['Close'], next_candle_ohlc['High'], next_candle_ohlc['Low'])
    return _run_trade_simulation_numba(
        predicted_probabilities, current_close, current_atr, next_candle_tuple,
        params['confidence_threshold'], params['sl_atr_multiplier'], params['tp_atr_multiplier'],
        config.BANKROLL, config.RISK_PERCENT, config.TAKER_FEE
    )

def calculate_sortino_ratio(trade_pnls: list, target_return: float = 0.0):
    if len(trade_pnls) < 5:
        return -1000.0
    returns = np.array(trade_pnls)
    mean_return = np.mean(returns)
    negative_returns = returns[returns < target_return]
    if len(negative_returns) == 0:
        return 1000.0 if mean_return > 0 else 0.0
    downside_deviation = np.std(negative_returns)
    if downside_deviation == 0:
        return 1000.0 if mean_return > 0 else 0.0
    return (mean_return - target_return) / downside_deviation
