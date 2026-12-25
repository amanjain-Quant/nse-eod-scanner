import os
import urllib.parse
import urllib.request
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

st.set_page_config(page_title="NSE EOD Scanner", page_icon="📈", layout="wide")

# Read Telegram credentials safely from Streamlit Secrets (or fallback env vars)
TELEGRAM_BOT_TOKEN = st.secrets.get("TELEGRAM_BOT_TOKEN", os.getenv("TELEGRAM_BOT_TOKEN", ""))
TELEGRAM_CHAT_ID = st.secrets.get("TELEGRAM_CHAT_ID", os.getenv("TELEGRAM_CHAT_ID", ""))
WATCHLIST_PATH = "watchlist.csv"


def send_telegram_alert(text: str) -> tuple[bool, str]:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False, "Set TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID in Streamlit Secrets."
    try:
        url = f"https://telegram.org{TELEGRAM_BOT_TOKEN.strip()}/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id": str(TELEGRAM_CHAT_ID).strip(),
            "text": text,
            "parse_mode": "Markdown"
        }).encode("utf-8")
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
        return True, "Sent to Telegram!"
    except Exception as e:
        return False, f"Telegram error: {e}"


def fetch_ticker_history(ticker: str) -> pd.DataFrame:
    df = yf.download(f"{ticker}.NS", period="1y", progress=False, auto_adjust=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    else:
        df["Adj Close"] = df["Adj Close"].fillna(df["Close"])
    return df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)


def generate_signal(row, df: pd.DataFrame, total_capital: float, risk_pct: float, max_slots: int) -> dict:
    ticker, strat, sleeve = row["Ticker"], row["Strategy"], row["Regime"]
    if df.empty or len(df) < 50:
        return {
            "Date": "N/A", "Ticker": ticker, "Sleeve": sleeve, "Strategy": strat,
            "Close": 0.0, "Action": "DATA ERROR", "Stop_Loss": 0.0,
            "Exit_Trigger": "Insufficient data", "Qty": 0, "Capital_INR": 0
        }

    adj = (df["Adj Close"] / df["Close"]).fillna(1.0)
    o, h, l, c = df["Open"] * adj, df["High"] * adj, df["Low"] * adj, df["Adj Close"]

    ema20, ema50, ema200 = c.ewm(span=20).mean(), c.ewm(span=50).mean(), c.ewm(span=200).mean()
    sma5, sma20 = c.rolling(5).mean(), c.rolling(20).mean()
    h20, l10 = h.rolling(20).max().shift(1), l.rolling(10).min().shift(1)
    bb_mid = c.rolling(10).mean()
    bb_low = bb_mid - 1.8 * c.rolling(10).std()
    delta = c.diff()
    rsi2 = 100 - (100 / (1 + delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean() /
                         (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean().replace(0, np.nan)))

    i = len(df) - 1
    dt_str = df["Date"].iloc[i].strftime("%Y-%m-%d")
    close_px = round(float(df["Close"].iloc[i]), 2)

    entry, exit_sig, stop_pct, rule_note = False, False, 0.06, ""
    if strat == "T1_Donchian_20_10":
        entry = (c.iloc[i] > h20.iloc[i]) and (ema50.iloc[i] > ema200.iloc[i])
        exit_sig = c.iloc[i] < l10.iloc[i]
        stop_pct, rule_note = 0.08, f"Trail 10D Low ({round(float(l10.iloc[i]), 2)})"
    elif strat == "T2_EMA20_Pullback":
        entry = (ema20.iloc[i] > ema50.iloc[i] > ema200.iloc[i]) and (l.iloc[i - 1] <= ema20.iloc[i - 1]) and (c.iloc[i] > ema20.iloc[i])
        exit_sig = c.iloc[i] < ema50.iloc[i]
        stop_pct, rule_note = 0.07, f"Trail 50EMA ({round(float(ema50.iloc[i]), 2)})"
    elif strat == "M1_Bollinger_PureFade":
        entry = c.iloc[i] < bb_low.iloc[i]
        exit_sig = c.iloc[i] >= bb_mid.iloc[i]
        stop_pct, rule_note = 0.06, f"Target 10SMA ({round(float(bb_mid.iloc[i]), 2)}) / 12D"
    elif strat == "M2_RSI2_PureSnapback":
        entry = (rsi2.iloc[i] < 8.0) and (c.iloc[i] < sma20.iloc[i])
        exit_sig = c.iloc[i] > sma5.iloc[i]
        stop_pct, rule_note = 0.06, f"Target 5SMA ({round(float(sma5.iloc[i]), 2)}) / 8D"

    stop_px = round(close_px * (1 - stop_pct), 2)
    qty = max(1, min(
        int((total_capital * risk_pct) // (close_px * stop_pct)),
        int((total_capital / max_slots) // close_px)
    ))
    status = "BUY 9:15 AM" if entry else ("EXIT IF HOLDING" if exit_sig else "WAIT / HOLD")

    return {
        "Date": dt_str, "Ticker": ticker, "Sleeve": sleeve, "Strategy": strat,
        "Close": close_px, "Action": status, "Stop_Loss": stop_px,
        "Exit_Trigger": rule_note, "Qty": qty if entry else 0,
        "Capital_INR": round(qty * close_px, 0) if entry else 0
    }


def build_telegram_summary(scan_df: pd.DataFrame) -> str:
    latest_dt = scan_df["Date"].max()
    buys = scan_df[scan_df["Action"] == "BUY 9:15 AM"]
    exits = scan_df[scan_df["Action"] == "EXIT IF HOLDING"]

    lines = [f"📊 *NSE EOD ORDER SHEET ({latest_dt})*\n"]
    if not buys.empty:
        lines.append("🟢 *NEW BUY SIGNALS (9:15 AM):*")
        for _, r in buys.iterrows():
            lines.append(f"• *{r['Ticker']}* ({r['Strategy']}): Buy {r['Qty']} @ ~₹{r['Close']} | SL ₹{r['Stop_Loss']}")
    else:
        lines.append("🟢 *NEW BUY SIGNALS:* None today")

    if not exits.empty:
        lines.append("\n🔴 *EXIT IF HOLDING:*")
        for _, r in exits.iterrows():
            lines.append(f"• *{r['Ticker']}* @ ₹{r['Close']} ({r['Exit_Trigger']})")
    return "\n".join(lines)


st.title("📈 NSE Mobile EOD Scanner")

with st.expander("⚙️ Capital & Risk Settings", expanded=False):
    total_capital = st.number_input("Total Capital (₹)", min_value=50000, value=500000, step=50000)
    risk_pct = st.slider("Risk per Trade (%)", 0.25, 3.0, 1.0, 0.25) / 100.0
    max_slots = st.number_input("Max Slots", min_value=1, max_value=20, value=6, step=1)
    auto_tg = st.checkbox("Auto-send Telegram on Scan", value=True)

if "wl_df" not in st.session_state:
    st.session_state["wl_df"] = pd.read_csv(WATCHLIST_PATH)

run_btn = st.button("🚀 Update & Scan Now", type="primary", use_container_width=True)

if run_btn or "scan_df" not in st.session_state:
    with st.spinner("Fetching latest NSE EOD prices..."):
        wl = st.session_state["wl_df"]
        results = [generate_signal(row, fetch_ticker_history(row["Ticker"]), total_capital, risk_pct, max_slots)
                   for _, row in wl.iterrows()]
        scan_df = pd.DataFrame(results)
        st.session_state["scan_df"] = scan_df
        if run_btn and auto_tg:
            ok, msg = send_telegram_alert(build_telegram_summary(scan_df))
            st.toast(msg, icon="✅" if ok else "⚠️")

scan_df = st.session_state["scan_df"]
buys_df = scan_df[scan_df["Action"] == "BUY 9:15 AM"]
exits_df = scan_df[scan_df["Action"] == "EXIT IF HOLDING"]

c1, c2, c3 = st.columns(3)
c1.metric("Latest Date", scan_df["Date"].max())
c2.metric("🟢 BUYs", len(buys_df))
c3.metric("🔴 EXITs", len(exits_df))

def color_action(val):
    if val == "BUY 9:15 AM":
        return "background-color: #1b5e20; color: white; font-weight: bold;"
    if val == "EXIT IF HOLDING":
        return "background-color: #b71c1c; color: white; font-weight: bold;"
    return "color: #9e9e9e;"

st.dataframe(
    scan_df[["Ticker", "Action", "Close", "Qty", "Stop_Loss", "Exit_Trigger", "Strategy", "Date"]]
    .style.map(color_action, subset=["Action"])
    .format({"Close": "₹{:.2f}", "Stop_Loss": "₹{:.2f}"}),
    use_container_width=True,
    hide_index=True
)

if st.button("📲 Send to Telegram Now", use_container_width=True):
    ok, msg = send_telegram_alert(build_telegram_summary(scan_df))
    st.success(msg) if ok else st.error(msg)

with st.expander("✏️ Edit Watchlist"):
    edited = st.data_editor(st.session_state["wl_df"], num_rows="dynamic", use_container_width=True)
    if st.button("Apply Watchlist Changes"):
        st.session_state["wl_df"] = edited
        st.success("Updated! Tap 'Update & Scan Now' above.")
