import os
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone, timedelta

# ============================================================
# CONFIGURATION (Set via Environment Variables in Cloud)
# ============================================================
SAMCO_API_KEY = os.getenv("SAMCO_API_KEY", "").strip()
SAMCO_API_SECRET = os.getenv("SAMCO_API_SECRET", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

TOTAL_CAPITAL = 500000.0
RISK_PER_TRADE_PCT = 0.01
MAX_SLOTS = 6
PROXIMITY_PCT = 0.01        # 1% range alert
POLL_INTERVAL_SEC = 30      # Check Samco live LTP every 30 seconds
WATCHLIST_PATH = "watchlist.csv"

SAMCO_BASE_URL = "https://tradeapi.samco.in"
IST = timezone(timedelta(hours=5, minutes=30))

# ============================================================
# 1. TELEGRAM PUSH ALERT
# ============================================================
def send_telegram(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Telegram Skipped - Missing Token/ChatID]:", text)
        return
    try:
        url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
            timeout=10
        )
        resp.raise_for_status()
        print("[Telegram Alert Sent]")
    except Exception as e:
        print(f"[Telegram Error]: {e}")

# ============================================================
# 2. SAMCO v3.2 SESSION TOKEN & LIVE LTP
# ============================================================
def get_samco_session_token() -> str:
    url = f"{SAMCO_BASE_URL}/session/token"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    payload = {"apiKey": SAMCO_API_KEY, "apiSecret": SAMCO_API_SECRET}
    r = requests.post(url, json=payload, headers=headers, timeout=15)
    data = r.json()
    token = data.get("sessionToken")
    if not token:
        raise RuntimeError(f"Samco Auth Failed: {data}")
    print("[Samco]: Session token generated successfully.")
    return token

def get_samco_ltp(session_token: str, ticker: str) -> float | None:
    url = f"{SAMCO_BASE_URL}/quote/getQuote"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "x-session-token": session_token
    }
    params = {"symbolName": ticker, "exchange": "NSE"}
    try:
        r = requests.get(url, headers=headers, params=params, timeout=10)
        data = r.json()
        ltp = data.get("lastTradedPrice") or data.get("ltp")
        return float(ltp) if ltp is not None else None
    except Exception as e:
        print(f"[Quote Error - {ticker}]: {e}")
        return None

# ============================================================
# 3. COMPUTE DAILY TRIGGER LEVELS BEFORE MARKET OPEN
# ============================================================
def calc_rsi2_trigger_price(c_series: pd.Series, raw_close: float, adj_factor: float) -> float:
    delta = c_series.diff()
    avg_gain_prev = delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean().iloc[-2]
    avg_loss_prev = (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean().iloc[-2]
    prev_adj_close = c_series.iloc[-2]
    target_rs = 8.0 / 92.0
    req_loss = (avg_gain_prev / target_rs) - avg_loss_prev
    if req_loss <= 0:
        return round(raw_close, 2)
    return round(float((prev_adj_close - req_loss) / adj_factor), 2)

def prepare_daily_levels(wl_df: pd.DataFrame) -> list[dict]:
    levels = []
    for _, row in wl_df.iterrows():
        ticker, strat = row["Ticker"].strip(), row["Strategy"].strip()
        df = yf.download(f"{ticker}.NS", period="1y", progress=False, auto_adjust=False)
        if df.empty or len(df) < 50:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        if "Adj Close" not in df.columns:
            df["Adj Close"] = df["Close"]
        else:
            df["Adj Close"] = df["Adj Close"].fillna(df["Close"])
        df = df.dropna(subset=["Close"]).reset_index(drop=True)

        adj = (df["Adj Close"] / df["Close"]).fillna(1.0)
        h, l, c = df["High"] * adj, df["Low"] * adj, df["Adj Close"]
        ema20, ema50, ema200 = c.ewm(span=20).mean(), c.ewm(span=50).mean(), c.ewm(span=200).mean()
        sma5, sma20 = c.rolling(5).mean(), c.rolling(20).mean()
        h20, l10 = h.rolling(20).max().shift(1), l.rolling(10).min().shift(1)
        bb_mid = c.rolling(10).mean()
        bb_low = bb_mid - 1.8 * c.rolling(10).std()

        i = len(df) - 1
        adj_i = float(adj.iloc[i])
        close_px = round(float(df["Close"].iloc[i]), 2)

        if strat == "T1_Donchian_20_10":
            if not (ema50.iloc[i] > ema200.iloc[i]):
                continue
            trig_px = round(float(h20.iloc[i] / adj_i), 2)
            direction, stop_pct = "ABOVE", 0.08
        elif strat == "T2_EMA20_Pullback":
            if not (ema20.iloc[i] > ema50.iloc[i] > ema200.iloc[i]):
                continue
            trig_px = round(float(ema20.iloc[i] / adj_i), 2)
            direction, stop_pct = "ABOVE", 0.07
        elif strat == "M1_Bollinger_PureFade":
            trig_px = round(float(bb_low.iloc[i] / adj_i), 2)
            direction, stop_pct = "BELOW", 0.06
        elif strat == "M2_RSI2_PureSnapback":
            sma20_px = round(float(sma20.iloc[i] / adj_i), 2)
            rsi_px = calc_rsi2_trigger_price(c, close_px, adj_i)
            trig_px = min(sma20_px, rsi_px)
            direction, stop_pct = "BELOW", 0.06
        else:
            continue

        # 1% Proximity Alert Price
        if direction == "BELOW":
            alert_px = round(trig_px * (1 + PROXIMITY_PCT), 2)   # e.g. 120 -> 121.20
        else:
            alert_px = round(trig_px * (1 - PROXIMITY_PCT), 2)   # e.g. 120 -> 118.80

        stop_px = round(trig_px * (1 - stop_pct), 2)
        qty = max(1, min(
            int((TOTAL_CAPITAL * RISK_PER_TRADE_PCT) // (trig_px * stop_pct)),
            int((TOTAL_CAPITAL / MAX_SLOTS) // trig_px)
        ))

        levels.append({
            "Ticker": ticker,
            "Strategy": strat,
            "Direction": direction,
            "Trigger_Px": trig_px,
            "Alert_1Pct_Px": alert_px,
            "Stop_Loss": stop_px,
            "Qty": qty
        })
    return levels

# ============================================================
# 4. MAIN LIVE LOOP (9:15 AM - 3:30 PM IST)
# ============================================================
def run_watcher():
    now_ist = datetime.now(IST)
    if now_ist.weekday() >= 5:
        print("Weekend - NSE closed. Exiting.")
        return

    token = get_samco_session_token()
    wl_df = pd.read_csv(WATCHLIST_PATH)
    targets = prepare_daily_levels(wl_df)

    if not targets:
        send_telegram(f"ℹ️ *Samco Live Watcher ({now_ist.strftime('%d-%b-%Y')})*\nNo eligible setups today.")
        return

    summary_lines = [f"🟢 *Samco Live Watcher Started ({now_ist.strftime('%d-%b-%Y')})*\nTracking {len(targets)} setups for 1% Entry Zone:"]
    for t in targets:
        op = "≤" if t["Direction"] == "BELOW" else "≥"
        summary_lines.append(f"• *{t['Ticker']}* ({t['Strategy']}): Alert {op} ₹{t['Alert_1Pct_Px']} (Entry ₹{t['Trigger_Px']})")
    send_telegram("\n".join(summary_lines))

    alerted_1pct = set()
    alerted_exact = set()

    while True:
        now_ist = datetime.now(IST)
        market_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
        market_close = now_ist.replace(hour=15, minute=30, second=0, microsecond=0)

        if now_ist < market_open:
            time.sleep(15)
            continue
        if now_ist > market_close:
            send_telegram("🏁 *NSE Market Closed (3:30 PM).* Live watcher stopped for today.")
            break

        for t in targets:
            ticker = t["Ticker"]
            ltp = get_samco_ltp(token, ticker)
            if ltp is None:
                continue

            trig = t["Trigger_Px"]
            alert_px = t["Alert_1Pct_Px"]

            if t["Direction"] == "BELOW":
                in_1pct = ltp <= alert_px
                hit_exact = ltp <= trig
            else:
                in_1pct = ltp >= alert_px
                hit_exact = ltp >= trig

            if hit_exact and ticker not in alerted_exact:
                alerted_exact.add(ticker)
                alerted_1pct.add(ticker)
                send_telegram(
                    f"🚨 *EXACT ENTRY HIT: {ticker}*\n"
                    f"Live LTP: *₹{ltp:.2f}* (Trigger: ₹{trig:.2f})\n"
                    f"Strategy: `{t['Strategy']}`\n"
                    f"Qty: *{t['Qty']}* | SL: *₹{t['Stop_Loss']:.2f}*"
                )
            elif in_1pct and ticker not in alerted_1pct:
                alerted_1pct.add(ticker)
                send_telegram(
                    f"⚠️ *WITHIN 1% ENTRY ZONE: {ticker}*\n"
                    f"Live LTP: *₹{ltp:.2f}* (Alert: ₹{alert_px:.2f} → Entry: ₹{trig:.2f})\n"
                    f"Strategy: `{t['Strategy']}`\n"
                    f"Planned Qty: *{t['Qty']}* | SL: *₹{t['Stop_Loss']:.2f}*"
                )

        time.sleep(POLL_INTERVAL_SEC)

if __name__ == "__main__":
    run_watcher()
