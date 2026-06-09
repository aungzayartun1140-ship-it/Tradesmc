import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ==================== PAGE CONFIG ====================
st.set_page_config(page_title="EagleEye XAUUSD Pro", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #0c0d14; color: #d1d4dc; }
.stTabs [data-baseweb="tab"] { color: #848e9c; font-size: 15px; font-weight: 500; }
.stTabs [aria-selected="true"] { color: #f0b90b !important; border-bottom-color: #f0b90b !important; }
.css-1r6g72q { background-color: #131722; border-radius: 8px; padding: 15px; }
</style>
""", unsafe_allow_html=True)

# ==================== DATA FETCHING ====================
@st.cache_data(ttl=300)
def fetch_data(symbol, period, interval):
    if symbol.upper() == "XAUUSD":
        yf_symbol = "GC=F"
    else:
        yf_symbol = symbol
    try:
        df = yf.download(yf_symbol, period=period, interval=interval, progress=False)
        if df.empty:
            return None
        return df
    except Exception as e:
        st.error(f"Download error: {e}")
        return None

def prepare_df(df):
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    date_col = 'Date' if 'Date' in df.columns else 'Datetime'
    df.rename(columns={date_col: 'datetime'}, inplace=True)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df['date_str'] = df['datetime'].dt.strftime('%Y-%m-%d %H:%M')
    df.columns = [c.lower() for c in df.columns]
    numeric = ['open','high','low','close','volume']
    for c in numeric:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df.dropna(subset=['open','high','low','close'], inplace=True)
    return df

# ==================== BASIC INDICATORS ====================
def calculate_indicators_basic(df):
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['ema_20'] = df['close'].ewm(span=20).mean()
    df['sma_50'] = df['close'].rolling(50).mean()
    return df

# ==================== BOS / CHoCH ====================
def detect_bos_choch(df, lookback=5):
    df['swing_high'] = df['high'].rolling(window=lookback, center=True).max()
    df['swing_low'] = df['low'].rolling(window=lookback, center=True).min()
    df['bos'] = "none"
    df['choch'] = False
    for i in range(lookback+1, len(df)-lookback):
        if df['high'].iloc[i] > df['swing_high'].iloc[i-1] and df['close'].iloc[i] > df['open'].iloc[i]:
            df.loc[df.index[i], 'bos'] = "bullish_bos"
        elif df['low'].iloc[i] < df['swing_low'].iloc[i-1] and df['close'].iloc[i] < df['open'].iloc[i]:
            df.loc[df.index[i], 'bos'] = "bearish_bos"
    for i in range(2, len(df)-2):
        if df['bos'].iloc[i-1] == "bullish_bos" and df['low'].iloc[i] < df['swing_low'].iloc[i-2]:
            df.loc[df.index[i], 'choch'] = True
        elif df['bos'].iloc[i-1] == "bearish_bos" and df['high'].iloc[i] > df['swing_high'].iloc[i-2]:
            df.loc[df.index[i], 'choch'] = True
    return df

# ==================== LIQUIDITY SWEEP ====================
def detect_liquidity_sweep(df, threshold=1.002):
    df['liq_sweep'] = False
    lookback = 10
    for i in range(lookback, len(df)-1):
        recent_high = df['high'].iloc[i-lookback:i].max()
        recent_low = df['low'].iloc[i-lookback:i].min()
        if df['high'].iloc[i] > recent_high * threshold and df['close'].iloc[i] < df['open'].iloc[i]:
            df.loc[df.index[i], 'liq_sweep'] = "bearish_sweep"
        elif df['low'].iloc[i] < recent_low * (2 - threshold) and df['close'].iloc[i] > df['open'].iloc[i]:
            df.loc[df.index[i], 'liq_sweep'] = "bullish_sweep"
    return df

# ==================== PREMIUM / DISCOUNT ZONE ====================
def calculate_premium_discount(df):
    high_52 = df['high'].rolling(50).max()
    low_52 = df['low'].rolling(50).min()
    range_52 = high_52 - low_52
    df['zone'] = "neutral"
    for i in range(50, len(df)):
        pos = (df['close'].iloc[i] - low_52.iloc[i]) / (range_52.iloc[i] + 1e-10)
        if pos > 0.618:
            df.loc[df.index[i], 'zone'] = "Premium (Overbought)"
        elif pos < 0.382:
            df.loc[df.index[i], 'zone'] = "Discount (Oversold)"
        else:
            df.loc[df.index[i], 'zone'] = "Fair Value"
    return df

# ==================== FIBONACCI AUTO ====================
def calculate_fib_levels(df):
    high_all = df['high'].max()
    low_all = df['low'].min()
    diff = high_all - low_all
    fib_50 = high_all - diff * 0.5
    fib_618 = high_all - diff * 0.618
    return round(fib_50, 2), round(fib_618, 2)

# ==================== MULTI TIMEFRAME TREND ====================
def get_mtf_trend(df_ht):
    if len(df_ht) < 20:
        return "neutral"
    last_close = df_ht['close'].iloc[-1]
    ema20 = df_ht['close'].ewm(span=20).mean().iloc[-1]
    if last_close > ema20 * 1.005:
        return "bullish"
    elif last_close < ema20 * 0.995:
        return "bearish"
    else:
        return "neutral"

# ==================== SMC: FVG & ORDER BLOCK ====================
def analyze_smc(df):
    fvg = [None] * len(df)
    ob = [None] * len(df)
    for i in range(2, len(df)):
        if df['low'].iloc[i] > df['high'].iloc[i-2]:
            fvg[i] = ('bullish', df['high'].iloc[i-2], df['low'].iloc[i])
        elif df['high'].iloc[i] < df['low'].iloc[i-2]:
            fvg[i] = ('bearish', df['low'].iloc[i-2], df['high'].iloc[i])
    for i in range(5, len(df)-5):
        if df['low'].iloc[i] < df['low'].iloc[i-5:i].min():
            ob[i] = ('bullish', df['low'].iloc[i-1], df['high'].iloc[i-1], i-1)
        elif df['high'].iloc[i] > df['high'].iloc[i-5:i].max():
            ob[i] = ('bearish', df['low'].iloc[i-1], df['high'].iloc[i-1], i-1)
    return fvg, ob

# ==================== CANDLESTICK PATTERNS ====================
def detect_all_patterns(df):
    patterns = [None] * len(df)
    for i in range(2, len(df)):
        O = df['open'].iloc[i]; H = df['high'].iloc[i]; L = df['low'].iloc[i]; C = df['close'].iloc[i]
        O1 = df['open'].iloc[i-1]; H1 = df['high'].iloc[i-1]; L1 = df['low'].iloc[i-1]; C1 = df['close'].iloc[i-1]
        body = abs(C-O)
        total_range = H-L if H-L>0 else 0.001
        if H<H1 and L>L1:
            patterns[i] = "Inside Bar ⬜"
        elif body <= total_range*0.1:
            patterns[i] = "Doji ⏳"
        elif ((O-L) if C>=O else (C-L)) > body*2 and ((H-C) if C>=O else (H-O)) < body*0.5:
            patterns[i] = "Hammer/PinBar 🔨"
        elif ((H-C) if C>=O else (H-O)) > body*2 and ((O-L) if C>=O else (C-L)) < body*0.5:
            patterns[i] = "Shooting Star 💫"
        elif C1<O1 and C>O and C>=O1 and O<=C1:
            patterns[i] = "Bullish Engulfing 🟢"
        elif C1>O1 and C<O and C<=O1 and O>=C1:
            patterns[i] = "Bearish Engulfing 🔴"
    return patterns

# ==================== SIGNAL GENERATOR (ALL FEATURES) ====================
def generate_composite_signal(df, ob_list, patterns, ht_trend, fib_50, fib_618):
    signals = []
    for i in range(10, len(df)):
        bos_bull = df['bos'].iloc[i] == "bullish_bos" if 'bos' in df else False
        bos_bear = df['bos'].iloc[i] == "bearish_bos" if 'bos' in df else False
        choch = df['choch'].iloc[i] if 'choch' in df else False
        liq_sweep_bull = df['liq_sweep'].iloc[i] == "bullish_sweep" if 'liq_sweep' in df else False
        liq_sweep_bear = df['liq_sweep'].iloc[i] == "bearish_sweep" if 'liq_sweep' in df else False
        zone = df['zone'].iloc[i] if 'zone' in df else "neutral"
        ob_bull = ob_list[i] and ob_list[i][0]=='bullish'
        ob_bear = ob_list[i] and ob_list[i][0]=='bearish'
        pattern_bull = patterns[i] in ["Hammer/PinBar 🔨", "Bullish Engulfing 🟢"]
        pattern_bear = patterns[i] in ["Bearish Engulfing 🔴", "Shooting Star 💫"]
        rsi = df['rsi'].iloc[i] if 'rsi' in df else 50
        macd_bull = df['macd'].iloc[i] > df['macd_signal'].iloc[i] if 'macd' in df else False

        # Buy signal
        if ht_trend != "bearish" and (bos_bull or liq_sweep_bull or ob_bull) and pattern_bull and (zone == "Discount" or rsi < 40):
            entry = df['close'].iloc[i]
            sl = df['low'].iloc[i-2:i].min()
            tp = entry + 2 * (entry - sl)
            signals.append({
                'time': df['date_str'].iloc[i],
                'type': 'BUY 🟢',
                'entry': round(entry,2),
                'sl': round(sl,2),
                'tp': round(tp,2),
                'rr': "1:2",
                'reason': f"BOS+{patterns[i]}+Discount Zone+RSI={round(rsi,1)}+HTF {ht_trend}"
            })
        # Sell signal
        elif ht_trend != "bullish" and (bos_bear or liq_sweep_bear or ob_bear) and pattern_bear and (zone == "Premium" or rsi > 60):
            entry = df['close'].iloc[i]
            sl = df['high'].iloc[i-2:i].max()
            tp = entry - 2 * (sl - entry)
            signals.append({
                'time': df['date_str'].iloc[i],
                'type': 'SELL 🔴',
                'entry': round(entry,2),
                'sl': round(sl,2),
                'tp': round(tp,2),
                'rr': "1:2",
                'reason': f"CHoCH/LiqSweep+{patterns[i]}+Premium Zone+RSI={round(rsi,1)}+HTF {ht_trend}"
            })
    return signals

# ==================== CHART WITH ALL MARKERS ====================
def create_chart_with_features(df, fvg_list, ob_list):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df['date_str'], open=df['open'], high=df['high'], low=df['low'], close=df['close'],
        name="XAUUSD", increasing_line_color='#26a69a', decreasing_line_color='#ef5350'
    ))
    # FVG zones
    for i in range(len(df)):
        if fvg_list[i]:
            color = 'rgba(38,166,154,0.12)' if fvg_list[i][0]=='bullish' else 'rgba(239,83,80,0.12)'
            x_end = min(i+6, len(df)-1)
            fig.add_shape(type="rect", x0=df['date_str'].iloc[i], x1=df['date_str'].iloc[x_end],
                          y0=fvg_list[i][1], y1=fvg_list[i][2], fillcolor=color, line_width=0)
        if ob_list[i]:
            color = 'rgba(41,98,255,0.15)' if ob_list[i][0]=='bullish' else 'rgba(255,109,0,0.15)'
            fig.add_shape(type="rect", x0=df['date_str'].iloc[ob_list[i][3]], x1=df['date_str'].iloc[i],
                          y0=ob_list[i][1], y1=ob_list[i][2], fillcolor=color, line_width=1)
    # BOS markers
    if 'bos' in df.columns:
        for idx in df[df['bos']!="none"].index:
            y_pos = df['high'].iloc[idx] if df['bos'].iloc[idx]=="bullish_bos" else df['low'].iloc[idx]
            symbol = "▲" if df['bos'].iloc[idx]=="bullish_bos" else "▼"
            fig.add_annotation(x=df['date_str'].iloc[idx], y=y_pos, text=symbol, showarrow=False,
                               font=dict(size=16, color="yellow"))
    fig.update_layout(template="plotly_dark", background_color='#131722', plot_bgcolor='#131722',
                      height=550, xaxis_rangeslider_visible=False)
    return fig

# ==================== MAIN APP ====================
def main():
    st.title("🦅 EAGLEEYE XAUUSD PRO DASHBOARD")
    st.caption("BOS • CHoCH • FVG • Order Block • Liquidity Sweep • Premium/Discount • MTF • Auto RR")

    st.sidebar.header("⚙️ Control Panel")
    asset = st.sidebar.selectbox("Asset", ["XAUUSD (Gold)"], index=0)
    timeframe = st.sidebar.selectbox("Base Timeframe", ["15m", "1h", "4h", "1d"], index=1)
    period = st.sidebar.selectbox("Data Range", ["5d", "1mo", "3mo", "6mo"], index=1)
    refresh = st.sidebar.button("🔄 Refresh Data")

    if refresh:
        st.cache_data.clear()

    df_base = fetch_data("XAUUSD", period, timeframe)
    if df_base is None or len(df_base) < 30:
        st.error("ဒေတာမလုံလောက်ပါ။ အင်တာနက်အဆက်အသွယ်စစ်ဆေးပါ။")
        return

    df_base = prepare_df(df_base)
    df_base = calculate_indicators_basic(df_base)
    df_base = detect_bos_choch(df_base)
    df_base = detect_liquidity_sweep(df_base)
    df_base = calculate_premium_discount(df_base)
    fib_50, fib_618 = calculate_fib_levels(df_base)

    # Higher timeframe
    if timeframe == "15m":
        ht_interval = "1h"
    elif timeframe == "1h":
        ht_interval = "4h"
    elif timeframe == "4h":
        ht_interval = "1d"
    else:
        ht_interval = "1wk"
    df_ht = fetch_data("XAUUSD", period, ht_interval)
    ht_trend = get_mtf_trend(df_ht) if df_ht is not None else "neutral"

    fvg_list, ob_list = analyze_smc(df_base)
    df_base['pattern'] = detect_all_patterns(df_base)
    signals = generate_composite_signal(df_base, ob_list, df_base['pattern'].tolist(),
                                         ht_trend, fib_50, fib_618)

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Pro Chart & Signals", "🎯 Strategy Matrix", "📅 Economic Calendar", "📋 Dashboard Setup"])

    with tab1:
        fig = create_chart_with_features(df_base, fvg_list, ob_list)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("🎯 Live Signal (Auto Risk Reward)")
        if signals:
            latest = signals[-1]
            st.success(f"**{latest['type']}**  |  Entry: ${latest['entry']}  |  SL: ${latest['sl']}  |  TP: ${latest['tp']}  |  RR: {latest['rr']}")
            st.info(f"**Reason:** {latest['reason']}")
        else:
            st.info("စနစ်နှင့်ကိုက်ညီသော Signal မရှိသေးပါ။")

        col1, col2, col3 = st.columns(3)
        col1.metric("HTF Trend", ht_trend.upper())
        col2.metric("Premium/Discount", df_base['zone'].iloc[-1] if 'zone' in df_base else "N/A")
        col3.metric("Last BOS", df_base['bos'].iloc[-1] if 'bos' in df_base else "None")

    with tab2:
        st.subheader("Advanced Features Dictionary")
        features = {
            "BOS (Break of Structure)": "Swing high/low ကိုဖြတ်ကျော်ပြီး trend ဆက်ခြင်း",
            "CHoCH (Change of Character)": "Trend direction ပြောင်းလဲခြင်း အချက်ပြ",
            "Liquidity Sweep": "Stop loss hunting ဖြစ်ပွားပြီး ပြန်ပြောင်းခြင်း",
            "Premium / Discount": "Fibonacci 61.8% အထက် Premium, 38.2% အောက် Discount",
            "Multi Timeframe": "Higher timeframe trend filter",
            "Auto RR": "Risk 1% : Reward 2% (fixed ratio 1:2)"
        }
        for k, v in features.items():
            st.markdown(f"**{k}:** {v}")

    with tab3:
        st.subheader("Economic News Impact (Gold Focus)")
        st.table(pd.DataFrame([
            {"Event": "CPI", "Impact": "High", "Gold Up": "CPI < Forecast", "Gold Down": "CPI > Forecast"},
            {"Event": "NFP", "Impact": "High", "Gold Up": "Jobs < Forecast", "Gold Down": "Jobs > Forecast"},
            {"Event": "FOMC", "Impact": "Critical", "Gold Up": "Dovish", "Gold Down": "Hawkish"}
        ]))

    with tab4:
        st.subheader("Live Technical Snapshot")
        last = df_base.iloc[-1]
        st.write(f"**RSI (14):** {last.get('rsi', 'N/A')}")
        st.write(f"**MACD:** {last.get('macd', 'N/A')} | Signal: {last.get('macd_signal', 'N/A')}")
        st.write(f"**Fibonacci 50%:** ${fib_50} | **61.8%:** ${fib_618}")
        st.write(f"**Current Zone:** {last.get('zone', 'N/A')}")
        st.write(f"**Recent Liquidity Sweep:** {'Yes' if last.get('liq_sweep', False) else 'No'}")

if __name__ == "__main__":
    main()
