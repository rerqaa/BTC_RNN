import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime, timedelta
import mplfinance as mpf
from tensorflow.keras.models import load_model
from joblib import load as joblib_load
import os

import config
from feature_engineering import create_features

class TradingDashboardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("BTC Trading Signal Dashboard")
        self.root.geometry("1400x1000")
        
        self.timeframes = {"30 минут": "30m", "4 часа": "4h", "1 день": "1d", "1 неделя": "1wk"}
        self.current_timeframe = "1d"
        self.df = None
        
        self.models = {}
        self.scaler = None
        self.model_loaded = False
        self.active_model_name = "Ensemble (Average)"
        
        self.last_signal = None
        self.last_confidence = None
        
        self.setup_ui()
        self.load_models_and_scaler()
        self.load_chart_data()
        
    def setup_ui(self):
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(fill=tk.X)
        
        ttk.Label(control_frame, text="Интервал:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=5)
        for name, interval in self.timeframes.items():
            btn = ttk.Button(control_frame, text=name, command=lambda i=interval: self.change_timeframe(i))
            btn.pack(side=tk.LEFT, padx=2)
        
        ttk.Separator(control_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=10, fill=tk.Y)
        
        ttk.Button(control_frame, text="Получить свежий сигнал", command=self.update_signal).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Обновить график", command=self.load_chart_data).pack(side=tk.RIGHT, padx=5)
        
        prediction_frame = ttk.LabelFrame(self.root, text="Сигнал и управление", padding="10")
        prediction_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(prediction_frame, text="Активная модель:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(0, 5))
        self.model_selector = ttk.Combobox(prediction_frame, state="readonly", width=30)
        self.model_selector.pack(side=tk.LEFT, padx=5)
        self.model_selector.bind("<<ComboboxSelected>>", self.on_model_select)
        self.signal_label = ttk.Label(prediction_frame, text="Нажмите 'Получить свежий сигнал'", font=('Arial', 11, 'bold'), foreground='gray')
        self.signal_label.pack(side=tk.LEFT, padx=15)
        
        sim_frame = ttk.LabelFrame(self.root, text="Калькулятор риска по сигналу", padding="10")
        sim_frame.pack(fill=tk.X, padx=10, pady=5)

        ttk.Label(sim_frame, text="Банк (USDT):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.bankroll_entry = ttk.Entry(sim_frame, width=15); self.bankroll_entry.grid(row=0, column=1, padx=5, pady=5)
        self.bankroll_entry.insert(0, str(config.BANKROLL))

        ttk.Label(sim_frame, text="Риск на сделку (%):").grid(row=0, column=2, padx=5, pady=5, sticky=tk.W)
        self.risk_pct_entry = ttk.Entry(sim_frame, width=10); self.risk_pct_entry.grid(row=0, column=3, padx=5, pady=5)
        self.risk_pct_entry.insert(0, str(config.RISK_PERCENT))
        
        ttk.Label(sim_frame, text="Кредитное плечо:").grid(row=0, column=4, padx=5, pady=5, sticky=tk.W)
        self.leverage_entry = ttk.Entry(sim_frame, width=10); self.leverage_entry.grid(row=0, column=5, padx=5, pady=5)
        self.leverage_entry.insert(0, "10")

        calc_button = ttk.Button(sim_frame, text="Рассчитать ордер по сигналу", command=self.calculate_order)
        calc_button.grid(row=0, column=6, padx=10, pady=5, sticky=tk.E)

        self.trade_details_label = ttk.Label(sim_frame, text="Получите сигнал и рассчитайте параметры сделки.", font=('Arial', 10), justify=tk.LEFT)
        self.trade_details_label.grid(row=1, column=0, columnspan=7, padx=5, pady=10, sticky=tk.W)
        
        self.plot_frame = ttk.Frame(self.root)
        self.plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def calculate_order(self):
        try:
            bankroll = float(self.bankroll_entry.get())
            risk_percent = float(self.risk_pct_entry.get())
            leverage = float(self.leverage_entry.get())

            if not all(x > 0 for x in [bankroll, risk_percent, leverage]):
                self.trade_details_label.config(text="Ошибка: Банк, риск и плечо должны быть > 0.", foreground='red')
                return

            if self.df is None or self.df.empty or self.last_signal is None or self.last_signal == 'FLAT':
                self.trade_details_label.config(text="Ошибка: Нет активного сигнала LONG/SHORT для расчета.", foreground='red')
                return
            
            df_with_features = create_features(self.df.copy())
            entry_price = df_with_features['Close'].iloc[-1]
            current_atr = df_with_features['ATR_14_value'].iloc[-1]
            
            sl_atr = config.SIMULATION_PARAMS['sl_atr_multiplier']
            tp_atr = config.SIMULATION_PARAMS['tp_atr_multiplier']
            
            if self.last_signal == "LONG":
                stop_loss = entry_price - (current_atr * sl_atr)
                take_profit = entry_price + (current_atr * tp_atr)
            else: # SHORT
                stop_loss = entry_price + (current_atr * sl_atr)
                take_profit = entry_price - (current_atr * tp_atr)
            
            risk_amount_usdt = bankroll * (risk_percent / 100)
            sl_distance_usd = abs(entry_price - stop_loss)
            if sl_distance_usd < 0.01:
                self.trade_details_label.config(text="Расчет невозможен: Stop Loss слишком близко.", foreground='orange')
                return

            quantity_btc = risk_amount_usdt / sl_distance_usd
            position_size_usdt = quantity_btc * entry_price
            required_margin = position_size_usdt / leverage
            risk_reward_ratio = abs(take_profit - entry_price) / sl_distance_usd
            
            result_text = (f"РЕКОМЕНДАЦИЯ ({self.last_signal}):\n"
                           f"Точка входа: ${entry_price:,.2f} | ATR: ${current_atr:,.2f}\n"
                           f"Stop Loss: ${stop_loss:,.2f} | Take Profit: ${take_profit:,.2f} | R/R: 1:{risk_reward_ratio:.2f}\n"
                           f"Оптимальный размер позиции: ${position_size_usdt:,.2f} (маржа ${required_margin:,.2f} с плечом x{leverage})")
            self.trade_details_label.config(text=result_text, foreground='darkblue', font=('Arial', 10, 'bold'))

        except Exception as e:
            self.trade_details_label.config(text=f"Ошибка при расчете: {e}", foreground='red')

    def load_models_and_scaler(self):
        try:
            if not os.path.exists(config.SCALER_PATH):
                self.signal_label.config(text=f"Файл scaler'a не найден", foreground='red'); return
            self.scaler = joblib_load(config.SCALER_PATH)

            model_files = []
            if os.path.exists(config.WINNER_MODEL_PATH):
                model_files.append(config.WINNER_MODEL_PATH)
            if os.path.isdir(config.MODELS_FOR_BATTLE_DIR):
                 model_files.extend(sorted([os.path.join(config.MODELS_FOR_BATTLE_DIR, f) for f in os.listdir(config.MODELS_FOR_BATTLE_DIR) if f.endswith('.keras')]))

            for model_path in model_files:
                self.models[os.path.basename(model_path)] = load_model(model_path, compile=False)

            if not self.models:
                self.model_loaded = False
                self.signal_label.config(text="Модели не найдены", foreground='red')
                self.model_selector['values'] = ["Нет моделей"]; self.model_selector.set("Нет моделей")
                return

            model_names = list(self.models.keys())
            if len(model_names) > 1:
                model_names.insert(0, "Ensemble (Average)")
            
            self.model_selector['values'] = model_names
            self.model_selector.set(self.active_model_name)
            self.model_loaded = True
            self.signal_label.config(text=f"Загружено {len(self.models)} моделей. Готов к работе.", foreground='darkgreen')

        except Exception as e:
            self.signal_label.config(text=f"Ошибка загрузки моделей: {e}", foreground='red')
            self.model_loaded = False
    
    def on_model_select(self, event=None):
        self.active_model_name = self.model_selector.get()
        self.last_signal, self.last_confidence = None, None
        self.signal_label.config(text=f"Модель изменена. Нажмите 'Получить свежий сигнал'.", foreground='blue')
        self.trade_details_label.config(text="Модель изменена. Получите новый сигнал и рассчитайте ордер.")

    def make_prediction(self, recent_data):
        if not self.model_loaded: return None
        try:
            df_with_features = create_features(recent_data.copy())
            feature_columns = self.scaler.get_feature_names_out()
            
            if len(df_with_features) < config.N_PAST_STEPS: return None

            data_for_prediction = df_with_features[feature_columns].tail(config.N_PAST_STEPS)
            scaled_data = self.scaler.transform(data_for_prediction)
            X = scaled_data.reshape(1, config.N_PAST_STEPS, -1)
            
            if self.active_model_name == "Ensemble (Average)":
                all_probs = [model.predict(X, verbose=0) for model in self.models.values()]
                probabilities = np.mean(all_probs, axis=0)[0]
            else:
                probabilities = self.models[self.active_model_name].predict(X, verbose=0)[0]

            predicted_class = np.argmax(probabilities)
            confidence = np.max(probabilities)
            signal = {0: 'SHORT', 1: 'FLAT', 2: 'LONG'}[predicted_class]
            
            return {'signal': signal, 'confidence': confidence}
        except Exception as e:
            print(f"Ошибка предсказания: {e}")
            return None
    
    def load_chart_data(self):
        try:
            btc = yf.Ticker("BTC-USD")
            days_to_fetch = {"30m": 60, "4h": 720, "1d": 1095, "1wk": 3650}.get(self.current_timeframe, 1095)
            start_date = datetime.now() - timedelta(days=days_to_fetch)
            self.df = btc.history(start=start_date, interval=self.current_timeframe)
            
            if self.df.empty: return
            self.plot_chart()
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить данные: {e}")
    
    def update_signal(self):
        if not self.model_loaded: return
        self.signal_label.config(text="Загрузка свежих данных...", foreground='blue')
        self.root.update_idletasks()
        
        try:
            # Fetch enough data for feature calculation
            recent_data = yf.Ticker("BTC-USD").history(period="10d", interval="1h")
            if recent_data.index.tz is not None:
                recent_data.index = recent_data.index.tz_localize(None)
            self.df = recent_data.copy()
        except Exception as e:
            self.signal_label.config(text=f"Ошибка загрузки данных: {e}", foreground='red')
            return
        
        if recent_data is None or len(recent_data) < config.N_PAST_STEPS + 100:
            self.signal_label.config(text="Недостаточно свежих данных для сигнала", foreground='orange')
            return
        
        prediction = self.make_prediction(recent_data)
        
        if prediction is None:
            self.signal_label.config(text="Ошибка при генерации сигнала", foreground='red')
            return
        
        self.last_signal = prediction['signal']
        self.last_confidence = prediction['confidence']
        
        color = {'LONG': 'green', 'SHORT': 'red', 'FLAT': 'gray'}.get(self.last_signal, 'black')
        signal_text = f"Сигнал: {self.last_signal} | Уверенность: {self.last_confidence:.1%}"
        self.signal_label.config(text=signal_text, foreground=color)
        
        self.plot_chart(with_signal=True)

    def change_timeframe(self, interval):
        self.current_timeframe = interval
        self.load_chart_data()

    def plot_chart(self, with_signal=False):
        for widget in self.plot_frame.winfo_children(): widget.destroy()
        if self.df is None or self.df.empty: return
        
        display_df = self.df.tail(100)
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [3, 1]})
        mc = mpf.make_marketcolors(up='g', down='r', wick='inherit', volume='in')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='--', y_on_right=False)
        
        mpf.plot(display_df, type='candle', style=s, ax=axes[0], volume=axes[1], ylabel='Цена (USD)', ylabel_lower='Объём')
        
        title = f'BTC/USD - {self.current_timeframe}'
        axes[0].set_title(title, fontsize=14, fontweight='bold')
        
        if with_signal and self.last_signal and self.last_signal != 'FLAT':
            last_candle = display_df.iloc[-1]
            last_time = display_df.index[-1]
            
            if self.last_signal == 'LONG':
                y_pos = last_candle['Low'] * 0.995
                marker = '^'
                color = 'green'
            else: # SHORT
                y_pos = last_candle['High'] * 1.005
                marker = 'v'
                color = 'red'
            
            axes[0].plot(last_time, y_pos, marker=marker, color=color, markersize=12, label=f'Сигнал: {self.last_signal}')
            axes[0].legend()

        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def main():
    root = tk.Tk()
    app = TradingDashboardApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
