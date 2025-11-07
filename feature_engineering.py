import pandas as pd
import numpy as np
import pandas_ta as ta

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers a set of technical analysis features for the model.
    """
    df = df.copy()

    df.ta.rsi(length=14, append=True)
    df.rename(columns={'RSI_14': 'RSI_14'}, inplace=True)

    ema_20 = df['Close'].ewm(span=20, adjust=False).mean()
    ema_50 = df['Close'].ewm(span=50, adjust=False).mean()
    df['distance_from_ema_20_pct'] = (df['Close'] - ema_20) / ema_20 * 100
    df['distance_from_ema_50_pct'] = (df['Close'] - ema_50) / ema_50 * 100

    atr_series = df.ta.atr(length=14, append=False)
    df['ATR_14_pct'] = (atr_series / df['Close']) * 100
    df['ATR_14_value'] = atr_series

    df.ta.adx(length=14, append=True)
    df.drop(columns=['DMP_14', 'DMN_14'], inplace=True)
    df.rename(columns={'ADX_14': 'ADX_14'}, inplace=True)

    bbands = df.ta.bbands(length=20, std=2, append=False)
    
    # pandas-ta can name the width/percent column differently, so we search for it.
    bb_width_col = next((col for col in ['BBB_20_2.0', 'BBP_20_2.0', 'BBW_20_2.0'] if col in bbands.columns), None)
    
    if bb_width_col:
        df['BBW_20_pct'] = bbands[bb_width_col]
    else:
        bb_upper = bbands[[col for col in bbands.columns if 'BBU' in col][0]]
        bb_lower = bbands[[col for col in bbands.columns if 'BBL' in col][0]]
        bb_mid = bbands[[col for col in bbands.columns if 'BBM' in col][0]]
        df['BBW_20_pct'] = ((bb_upper - bb_lower) / bb_mid) * 100

    ema_200 = df['Close'].ewm(span=200, adjust=False).mean()
    df['ema_200_slope_pct'] = (ema_200 - ema_200.shift(10)) / ema_200.shift(10) * 100

    volume_sma_50 = df['Volume'].rolling(window=50, min_periods=1).mean()
    df['volume_ratio_sma50'] = df['Volume'] / volume_sma_50
    df['volume_ratio_sma50'].replace([np.inf, -np.inf], np.nan, inplace=True)
    df['volume_ratio_sma50'].fillna(1.0, inplace=True)

    df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['day_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df['day_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)

    df.dropna(inplace=True)

    return df
