import os
import json
from datetime import datetime
import pandas as pd
from bdshare import get_current_trade_data

LOG_FILE = "predictions_log.csv"
WEIGHTS_FILE = "weights.json"
STATS_FILE = "accuracy_report.json"

WATCHLIST = [
    "GP",
    "SQURPHARMA",
    "BATBC",
    "BRACBANK",
    "RENATA",
    "BXPHARMA",
    "ROBI",
    "LAFARGEHOL",
]


def load_weights():
    if os.path.exists(WEIGHTS_FILE):
        with open(WEIGHTS_FILE, "r") as f:
            return json.load(f)
    return {
        "rsi_weight": 1.0,
        "ema_weight": 1.0,
        "volume_weight": 1.0,
        "learning_rate": 0.1,
    }


def save_weights(weights):
    with open(WEIGHTS_FILE, "w") as f:
        json.dump(weights, f, indent=2)


def clamp_weight(val):
    return max(0.2, min(3.0, round(val, 3)))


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
    score = 0
    price_change = row.get("change", 0)
    volume = row.get("volume", 0)
    if pd.isna(price_change):
        price_change = 0
    if pd.isna(volume):
        volume = 0

    if price_change > 0:
        rsi_signal = 1
    elif price_change < 0:
        rsi_signal = -1
    else:
        rsi_signal = 0

    vol_signal = 1 if volume > 100000 else 0

    if price_change > 0.5:
        ema_signal = 1
    elif price_change < -0.5:
        ema_signal = -1
    else:
        ema_signal = 0

    score += rsi_signal * weights["rsi_weight"]
    score += vol_signal * weights["volume_weight"]
    score += ema_signal * weights["ema_weight"]

    if score >= 1.0:
        prediction = "UP"
    elif score <= -1.0:
        prediction = "DOWN"
    else:
        prediction = "NEUTRAL"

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

        pred_date = datetime.strptime(str(row["date"]), "%Y-%m-%d")
        if (today - pred_date).days < 14:
            continue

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

        cond_up = pred == "UP" and pct_change >= 1.0
        cond_down = pred == "DOWN" and pct_change <= -1.0
        cond_neut = pred == "NEUTRAL" and abs(pct_change) < 1.0
        is_correct = cond_up or cond_down or cond_neut

        log_df.at[idx, "exit_price"] = current_price
        log_df.at[idx, "actual_pct_change"] = round(pct_change, 2)
        log_df.at[idx, "status"] = "CORRECT" if is_correct else "WRONG"
        updated_count += 1

        reward = lr if is_correct else -lr
        if row["rsi_signal"] != 0:
            weights["rsi_weight"] = clamp_weight(weights["rsi_weight"] + reward)
        if row["vol_signal"] != 0:
            weights["volume_weight"] = clamp_weight(
                weights["volume_weight"] + reward
            )
        if row["ema_signal"] != 0:
            weights["ema_weight"] = clamp_weight(weights["ema_weight"] + reward)

    if updated_count > 0:
        log_df.to_csv(LOG_FILE, index=False)
        save_weights(weights)

        done = log_df[log_df["status"].isin(["CORRECT", "WRONG"])]
        if len(done) > 0:
            correct_count = len(done[done["status"] == "CORRECT"])
            acc = (correct_count / len(done)) * 100
        else:
            acc = 0

        report = {
            "last_updated": today.strftime("%Y-%m-%d"),
            "total_evaluated": len(done),
            "accuracy_percent": round(acc, 2),
            "current_weights": weights,
        }
        with open(STATS_FILE, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Evaluated {updated_count} rows. Accuracy: {acc:.2f}%")

    return weights


def main():
    current_df = fetch_dse_prices()
    if current_df is None or current_df.empty:
        print("No DSE data received.")
        return

    weights = load_weights()
    weights = evaluate_and_learn(current_df, weights)

    today_str = datetime.now().strftime("%Y-%m-%d")
    new_rows = []
    for sym in WATCHLIST:
        match = current_df[current_df["symbol"] == sym]
        if match.empty:
            continue
        row = match.iloc[0]
        pred, score, r_sig, v_sig, e_sig = make_signal(row, weights)
        new_rows.append(
            {
                "date": today_str,
                "symbol": sym,
                "entry_price": float(row["ltp"]),
                "prediction": pred,
                "score": score,
                "rsi_signal": r_sig,
                "vol_signal": v_sig,
                "ema_signal": e_sig,
                "exit_price": None,
                "actual_pct_change": None,
                "status": "PENDING",
            }
        )

    new_df = pd.DataFrame(new_rows)
    if os.path.exists(LOG_FILE):
        old_df = pd.read_csv(LOG_FILE)
        is_same
