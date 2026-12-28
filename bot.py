import os
import json
from datetime import datetime
import pandas as pd
from bdshare import get_current_trade_data

LOG_FILE = "predictions_log.csv"
WEIGHTS_FILE = "weights.json"
WATCHLIST = ["GP", "SQURPHARMA", "BATBC", "BRACBANK", "RENATA", "BXPHARMA", "ROBI", "LAFARGEHOL"]

def main():
    print("Starting DSE bot...")
    try:
        df = get_current_trade_data()
        print("Rows fetched from DSE:", len(df))
    except Exception as e:
        print("Error fetching DSE data:", e)
        return

    if df is None or df.empty:
        print("No data received from DSE.")
        return

    df["ltp"] = pd.to_numeric(df["ltp"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["change"] = pd.to_numeric(df["change"], errors="coerce")

    today_str = datetime.now().strftime("%Y-%m-%d")
    rows = []
    for sym in WATCHLIST:
        match = df[df["symbol"] == sym]
        if match.empty:
            continue
        row = match.iloc[0]
        change = 0 if pd.isna(row["change"]) else float(row["change"])
        pred = "UP" if change > 0 else ("DOWN" if change < 0 else "NEUTRAL")
        rows.append({
            "date": today_str,
            "symbol": sym,
            "entry_price": float(row["ltp"]),
            "prediction": pred,
            "status": "PENDING"
        })

    new_df = pd.DataFrame(rows)
    if os.path.exists(LOG_FILE):
        old_df = pd.read_csv(LOG_FILE)
        final_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        final_df = new_df

    final_df.to_csv(LOG_FILE, index=False)
    print("Saved predictions_log.csv with", len(rows), "stocks!")

if __name__ == "__main__":
    main()
