import json
from datetime import datetime, timezone, timedelta
import yfinance as yf
import pandas as pd

# ================= 參數設定 =================
ETF_TICKER = "0050.TW"
ETF_BB_POS_THRESHOLD = -10.0   # 0050 布林位階門檻 (-10 代表下軌)
VOL_MULTIPLIER = 2.0           # 爆量倍數門檻 (20日均量的幾倍)
SCAN_PERIOD = "3y"             # 0050 與台灣 50 成分股計算歷史地板線的回溯區間
QUANTILE_LEVEL = 0.05          # 純負乖離第 5 百分位數 (即第 95% 極端負乖離)

TW50_TICKERS = {
    "2330.TW": "台積電", "2317.TW": "鴻海", "2454.TW": "聯發科", "2308.TW": "台達電",
    "2382.TW": "廣達", "2881.TW": "富邦金", "2882.TW": "國泰金", "2891.TW": "中信金",
    "3711.TW": "日月光投控", "2303.TW": "聯電", "2412.TW": "中華電", "2886.TW": "兆豐金",
    "2884.TW": "玉山金", "2357.TW": "華碩", "3231.TW": "緯創", "2345.TW": "智邦",
    "3034.TW": "聯詠", "2885.TW": "元大金", "2892.TW": "第一金", "5880.TW": "合庫金",
    "2880.TW": "華南金", "1216.TW": "統一", "2002.TW": "中鋼", "2301.TW": "光寶科",
    "2327.TW": "國巨", "2379.TW": "瑞昱", "2395.TW": "研華", "3008.TW": "大立光",
    "3045.TW": "台灣大", "4904.TW": "遠傳", "2603.TW": "長榮", "2609.TW": "陽明",
    "2883.TW": "凱基金", "2887.TW": "台新金", "2890.TW": "永豐金", "5871.TW": "中租-KY",
    "5876.TW": "上海商銀", "6669.TW": "緯穎", "3017.TW": "奇鋐", "3661.TW": "世芯-KY",
    "2207.TW": "和泰車", "1301.TW": "台塑", "1303.TW": "南亞", "1326.TW": "台化",
    "1101.TW": "台泥", "2912.TW": "統一超", "4938.TW": "和碩", "2376.TW": "技嘉",
    "2383.TW": "台光電", "2360.TW": "致茂"
}
# ===========================================


def fetch_0050():
    # 改抓 3 年資料，動態計算 0050 最新 95% 純負乖離地板線
    df = yf.download(ETF_TICKER, period=SCAN_PERIOD, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["MA20"] = df["Close"].rolling(20).mean()
    df["STD20"] = df["Close"].rolling(20).std(ddof=0)
    df["BB_Upper"] = df["MA20"] + 2 * df["STD20"]
    df["BB_Lower"] = df["MA20"] - 2 * df["STD20"]
    df["Bias20"] = (df["Close"] - df["MA20"]) / df["MA20"] * 100
    df["BB_Pos"] = ((df["Close"] - df["MA20"]) / (2 * df["STD20"])) * 10
    df["Vol_Lots"] = df["Volume"] / 1000
    df["Vol_MA20"] = df["Vol_Lots"].rolling(20).mean()
    df["Vol_Ratio"] = df["Vol_Lots"] / df["Vol_MA20"]
    df["Pct"] = df["Close"].pct_change() * 100

    # 動態計算 0050 近 3 年純負乖離第 95% 門檻
    neg_biases = df.loc[df["Bias20"] < 0, "Bias20"].dropna()
    etf_floor_threshold = float(neg_biases.quantile(QUANTILE_LEVEL))
    df["Floor_Price"] = df["MA20"] * (1 + etf_floor_threshold / 100)

    # 圖表維持只畫最近 60 個交易日，手機好閱讀
    df_valid = df.dropna().tail(60).copy()
    latest = df_valid.iloc[-1]

    close = float(latest["Close"])
    ma20 = float(latest["MA20"])
    floor_p = float(latest["Floor_Price"])
    bb_low = float(latest["BB_Lower"])
    target_p = min(floor_p, bb_low)
    bias = float(latest["Bias20"])
    bb_pos = float(latest["BB_Pos"])
    vol_
