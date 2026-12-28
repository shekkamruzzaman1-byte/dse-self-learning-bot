import os
import json
from datetime import datetime, timedelta
import pandas as pd
from bdshare import get_current_trade_data

LOG_FILE = "predictions_log.csv"
WEIGHTS_FILE = "weights.json"
STATS_FILE = "accuracy_report.json"

# Track korar jonno kichu popular DSE stock (chaile aro barate paro)
WATCHLIST = ["GP", "SQURPHARMA", "BATBC", "BRACBANK", "RENATA", "BXPHARMA", "ROBI", "LAFARGEHOL"]

def load_weights():
    if os.path.exists(WEIGHTS_FILE):
        with open(WEIGHTS_FILE, "r") as f:
            return json.load(f)
    return {"rsi_weight": 1.0, "ema_weight": 1.0, "volume_weight": 1.0, "learning_rate": 0.1}

def save_weights(weights):
    with open(WEIGHTS_FILE, "w") as f:
        json.dump(weights, f, indent=2)

def fetch_dse_prices():
    try:
        df = get_current_trade_data()
        df["ltp"] = pd.to_numeric(df["ltp"], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        df["change"] = pd.to_numeric(df["change"], errors="coerce")
        return df
    except Exception as e:
        print(f"Error fetching DSE data: {e}")
        return None

def make_signal(row, weights):
    """
    Basic multi-factor scoring system.
    (Porobortite amra historical RSI & EMA add korbo)
    """
    score = 0
    price_change = row.get("change", 0) or 0
    volume = row.get("volume", 0) or 0

    # Simple momentum proxy (rsi_weight)
    rsi_signal = 1 if price_change > 0 else (-1 if price_change < 0 else 0)
    score += rsi_signal * weights["rsi_weight"]

    # Volume spike proxy (volume_weight)
    vol_signal = 1 if volume > 100000 else 0
    score += vol_signal * weights["volume_weight"]

    # Trend proxy (ema_weight)
    ema_signal = 1 if price_change > 0.5 else (-1 if price_change < -0.5 else 0)
    score += ema_signal * weights["ema_weight"]

    prediction = "UP" if score >= 1.0 else ("DOWN" if score <= -1.0 else "NEUTRAL")
    return prediction, round(score, 2), rsi_signal, vol_signal, ema_signal

def evaluate_and_learn(current_df, weights):
    if not os.path.exists(LOG_FILE):
        return weights

    log_df = pd.read_csv(LOG_FILE)
    today = datetime.now()
    lr = weights.get("learning_rate", 0.1)
    updated_count = 0

    for idx, row in log_df.iterrows():
        if row["status"] != "PENDING":
            continue

        pred_date = datetime.strptime(row["date"], "%Y-%m-%d")
        # 14 din (2 week) purono hoyeche kina check
        if (today - pred_date).days >= 14:
            symbol = row["symbol"]
            match = current_df[current_df["symbol"] == symbol]
            if match.empty:
                continue

            current_price = float(match.iloc[0]["ltp"])
            entry_price = float(row["entry_price"])
            if entry_price <= 0:
                continue

            pct_change = ((current_price - entry_price) / entry_price) * 100
            pred = row["prediction"]

            is_correct = (
                (pred == "UP" and pct_change >= 1.0) or
                (pred == "DOWN" and pct_change <= -1.0) or
                (pred == "NEUTRAL" and abs(pct_change) < 1.0)
            )

            log_df.at[idx, "exit_price"] = current_price
            log_df.at[idx, "actual_pct_change"] = round(pct_change, 2)
            log_df.at[idx, "status"] = "CORRECT" if is_correct else "WRONG"
            updated_count += 1

            # --- Self-Learning: Weight Adjustment ---
          if row["rsi_signal"] != 0:
                weights["rsi_weight"] = max(0.2, min(3.0, round(weights["rsi_weight"] + reward, 3)))
            if row["vol_signal"] != 0:
                weights["volume_weight"] = max(0.2, min(3.0, round(weights["volume_weight"] + reward, 3)))
            if row["ema_signal"] != 0:
                weights["ema_weight"] = max(0.2, min(3.0, round(weights["ema_weight"] + reward, 3)))
