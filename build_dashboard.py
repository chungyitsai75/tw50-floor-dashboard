import json
import os
import urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np
import yfinance as yf
import pandas as pd

# ================= 參數設定 =================
ETF_TICKER = "0050.TW"
ETF_FLOOR_THRESHOLD = -4.89    # 0050 固定月線負乖離門檻 (%)
ETF_BB_POS_THRESHOLD = -10.0   # 0050 布林位階門檻 (-10 代表下軌)
VOL_MULTIPLIER = 2.0           # 紅 ▲：爆量倍數門檻 (前 20 日均量的 2.0 倍)
TRIAL_VOL_MULTIPLIER = 1.5     # 橘 ●：出量倍數門檻 (前 20 日均量的 1.5 倍)
ETF_PERIOD = "10y"             # 0050 回測期間（與 floor_alert.py 一致）
STOCK_SCAN_PERIOD = "10y"      # 個股資料期間（與 floor_alert.py 的 STOCK_PERIOD 一致）
STOCK_ROLLING_DAYS = 250       # 個股地板線滾動天數（含當天，與 floor_alert.py 一致）
MIN_NEG_SAMPLES = 20           # 個股負乖離最低樣本數（與 floor_alert.py 一致）
QUANTILE_LEVEL = 0.05          # 純負乖離第 5 百分位數 (即第 95% 極端負乖離)
ETF_FWD_HOLDS = [60, 120]      # 0050 訊號統計：訊號日買進後持有的交易日數（與 floor_alert.py 一致）
COST_PCT = 0.1425 * 2 + 0.1    # 0050 統計扣除的來回成本 %（與 floor_alert.py 一致）
LIVE_QUOTE_URL = "https://tw50-quote.chungyitsai75.workers.dev/"            # Cloudflare Worker 網址（盤中即時報價用）；留空則不顯示即時區塊

# ====================================================================================

# ================= 證交所官方資料補缺（floor_alert.py 與 build_dashboard.py 共用，兩邊內容一致） =================
import urllib.request as _twse_urlreq

TWSE_URLS = [
    "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY?date={ym}01&stockNo={no}&response=json",
    "https://www.twse.com.tw/exchangeReport/STOCK_DAY?response=json&date={ym}01&stockNo={no}",
]


def _twse_num(s):
    s = str(s).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def fetch_twse_daily(stock_no: str, months: int = 2) -> pd.DataFrame:
    """抓證交所官方每日行情（本月起往前 months 個月），回傳 Open/High/Low/Close/Volume(股)；失敗回傳空表"""
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    rows = []
    for k in range(months):
        ym = (today.replace(day=1) - pd.DateOffset(months=k)).strftime("%Y%m")
        for tpl in TWSE_URLS:
            try:
                req = _twse_urlreq.Request(tpl.format(ym=ym, no=stock_no), headers={"User-Agent": "Mozilla/5.0"})
                with _twse_urlreq.urlopen(req, timeout=10) as resp:
                    js = json.loads(resp.read().decode("utf-8"))
                if js.get("stat") != "OK" or not js.get("data"):
                    continue
                f = js["fields"]
                i_d, i_v = f.index("日期"), f.index("成交股數")
                i_o, i_h, i_l, i_c = f.index("開盤價"), f.index("最高價"), f.index("最低價"), f.index("收盤價")
                for r in js["data"]:
                    y, m, d = str(r[i_d]).strip().split("/")
                    close = _twse_num(r[i_c])
                    if close is None:          # 當天無成交（"--"）
                        continue
                    rows.append({
                        "Date": pd.Timestamp(int(y) + 1911, int(m), int(d)),
                        "Open": _twse_num(r[i_o]), "High": _twse_num(r[i_h]),
                        "Low": _twse_num(r[i_l]), "Close": close, "Volume": _twse_num(r[i_v]),
                    })
                break                          # 這個月份已成功，不用試下一個網址
            except Exception as e:
                print(f"⚠️ 證交所 {stock_no} {ym} 資料抓取失敗（{type(e).__name__}）")
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("Date").set_index("Date").sort_index()


def patch_with_twse(df: pd.DataFrame, stock_no: str = "0050") -> tuple:
    """用證交所官方資料補 Yahoo 缺漏的交易日，並以官方收盤更新最新一天。
    回傳 (補好的 df, 說明文字, 是否成功取得官方資料, 官方交易日集合)"""
    tw = fetch_twse_daily(stock_no)
    if tw.empty:
        return df, "證交所資料無法取得，僅使用 Yahoo", False, set()

    df = df.copy()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.DatetimeIndex(df.index).normalize()
    cols = ["Open", "High", "Low", "Close", "Volume"]
    yahoo_dates = set(df.index)
    added, updated = [], []

    for d, row in tw.iterrows():
        if d < df.index.min():
            continue
        if d not in yahoo_dates:
            # Yahoo 是還原權值價：用「之後最近一個共同交易日」的比例換算，避免除息前後價格不連續
            later = [x for x in tw.index if x > d and x in yahoo_dates]
            ratio = (df.loc[later[0], "Close"] / tw.loc[later[0], "Close"]) if later else 1.0
            new = {c: row[c] * ratio for c in ["Open", "High", "Low", "Close"]}
            new["Volume"] = row["Volume"]
            for c in df.columns:
                new.setdefault(c, np.nan)
            df.loc[d] = pd.Series(new)
            added.append(d)

    df = df.sort_index()
    last_tw = tw.index.max()
    if last_tw == df.index.max() and last_tw in yahoo_dates:
        # 最新一天以官方收盤為準（最新一天之後不會再有除息調整，官方價＝還原價）
        if abs(df.loc[last_tw, "Close"] - tw.loc[last_tw, "Close"]) > 0.001:
            updated.append(last_tw)
        for c in cols:
            if c in df.columns and pd.notna(tw.loc[last_tw, c]):
                df.loc[last_tw, c] = tw.loc[last_tw, c]

    parts = []
    if added:
        parts.append("已用證交所補上 " + "、".join(d.strftime("%m/%d") for d in added))
    if updated:
        parts.append("最新收盤已改用證交所數字")
    note = "；".join(parts) if parts else "已與證交所核對"
    return df, note, True, set(tw.index)


def find_missing_days(index, official_days: set = None, lookback: int = 10) -> list:
    """找出最近 lookback 個交易日之間缺少的日子。
    有官方交易日清單時，以官方為準（國定假日不會誤判）；沒有時，以「平日」推估（國定假日可能誤判）"""
    idx = pd.DatetimeIndex(index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    if len(idx) < 2:
        return []
    recent = idx[-lookback:]
    have = set(recent)
    if official_days:
        expected = [d for d in official_days if recent.min() <= d <= recent.max()]
    else:
        expected = list(pd.bdate_range(recent.min(), recent.max()))
    return sorted(d for d in expected if d not in have)
# ==============================================================================================================

# ================= 台灣 50 成分股名單（floor_alert.py 與 build_dashboard.py 共用，兩邊內容一致） =================
# 1. 優先抓元大投信官方「0050 每日持股」；2. 失敗才用內建名單，並自動套用已公布的定期審核調整；
# 3. 內建名單超過下一次定期審核生效日還沒更新，回傳過期警告。
YUANTA_PCF_URL = (
    "https://etfapi.yuantaetfs.com/ectranslation/api/bridge?APIType=ETFAPI&CompanyName=YUANTAFUNDS"
    "&FuncId=PCF%2FDaily&AppName=ETF&Device=3&Platform=ETF&ticker=0050"
)
BACKUP_LIST_DATE = "2026-12-11"   # 內建名單核對日（元大官方持股，與 ToAlpha 交叉比對一致）
BACKUP_TW50_TICKERS = {
    "2330.TW": "台積電", "2454.TW": "聯發科", "2317.TW": "鴻海", "2308.TW": "台達電",
    "3711.TW": "日月光投控", "1303.TW": "南亞", "2383.TW": "台光電", "2891.TW": "中信金",
    "2881.TW": "富邦金", "2303.TW": "聯電", "2882.TW": "國泰金", "3037.TW": "欣興",
    "2345.TW": "智邦", "3017.TW": "奇鋐", "2887.TW": "台新新光金", "2382.TW": "廣達",
    "2885.TW": "元大金", "2412.TW": "中華電", "2884.TW": "玉山金", "2886.TW": "兆豐金",
    "2327.TW": "國巨", "2357.TW": "華碩", "2890.TW": "永豐金", "3443.TW": "創意",
    "2883.TW": "凱基金", "3231.TW": "緯創", "6669.TW": "緯穎", "3653.TW": "健策",
    "6446.TW": "藥華藥", "2892.TW": "第一金", "1216.TW": "統一", "2408.TW": "南亞科",
    "2301.TW": "光寶科", "2880.TW": "華南金", "2360.TW": "致茂", "3008.TW": "大立光",
    "2059.TW": "川湖", "2344.TW": "華邦電", "2395.TW": "研華", "2603.TW": "長榮",
    "5880.TW": "合庫金", "4958.TW": "臻鼎-KY", "3665.TW": "貿聯-KY", "2368.TW": "金像電",
    "2449.TW": "京元電子", "4904.TW": "遠傳", "3045.TW": "台灣大", "7769.TW": "鴻勁",
    "8046.TW": "南電", "6505.TW": "台塑化",
}
# 已公布、但還沒反映在內建名單的定期審核：(生效日：當天收盤後生效, 加入, 剔除)
TW50_PENDING_CHANGES = [
    ("2026-12-18", {"1301.TW": "台塑"}, ["2449.TW"]),
]


def _third_friday(y: int, m: int) -> pd.Timestamp:
    first = pd.Timestamp(y, m, 1)
    return first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)


def _next_review_after(d: pd.Timestamp) -> pd.Timestamp:
    """d 之後的下一次定期審核生效日（3／6／9／12 月第三個週五）"""
    y, m = d.year, d.month
    for _ in range(5):
        if m in (3, 6, 9, 12) and _third_friday(y, m) > d:
            return _third_friday(y, m)
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return _third_friday(y, m)


def _tw_today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()


def backup_tw50_list(today: pd.Timestamp = None) -> tuple:
    """內建名單 ＋ 已生效的調整；回傳 (名單, 說明, 過期警告)"""
    today = today or _tw_today()
    tickers = dict(BACKUP_TW50_TICKERS)
    base = pd.Timestamp(BACKUP_LIST_DATE)
    applied = []
    for eff, add, remove in TW50_PENDING_CHANGES:
        eff_d = pd.Timestamp(eff)
        if today > eff_d:               # 生效日收盤後才換，所以要過了生效日當天
            for t in remove:
                tickers.pop(t, None)
            tickers.update(add)
            applied.append(eff_d.strftime("%m/%d"))
            base = max(base, eff_d)
    # 「下一次審核」要從已知的最後一次調整往後算（已公布的調整本身不算過期）
    known_last = max([pd.Timestamp(BACKUP_LIST_DATE)] + [pd.Timestamp(e) for e, _, _ in TW50_PENDING_CHANGES])
    nxt = _next_review_after(known_last)
    label = f"內建名單（{BACKUP_LIST_DATE} 核對" + (f"，已套用 {'、'.join(applied)} 調整" if applied else "") + f"，{len(tickers)}檔）"
    warn = ""
    if today > nxt:
        warn = f"成分股名單可能過期：已過 {nxt.strftime('%Y/%m/%d')} 定期調整，請更新程式內建名單"
    return tickers, label, warn


def fetch_tw50_list() -> tuple:
    """回傳 (名單 dict, 來源說明, 過期警告字串；沒問題時為空字串)"""
    try:
        req = _twse_urlreq.Request(YUANTA_PCF_URL, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        with _twse_urlreq.urlopen(req, timeout=15) as resp:
            js = json.loads(resp.read().decode("utf-8"))
        rows = (js.get("FundWeights") or {}).get("StockWeights") or []
        tickers = {}
        for r in rows:
            code = str(r.get("code") or "").strip()
            name = str(r.get("name") or "").strip().rstrip("*")
            if code.isdigit() and len(code) == 4 and name:
                tickers[f"{code}.TW"] = name
        trandate = str((js.get("PCF") or {}).get("trandate") or "")
        if 45 <= len(tickers) <= 55:
            d = pd.Timestamp(trandate) if len(trandate) == 8 else None
            label = f"元大官方持股（{d.strftime('%Y/%m/%d') if d is not None else '日期不明'}，{len(tickers)}檔）"
            warn = ""
            if d is not None and (_tw_today() - d).days > 10:
                warn = f"元大持股資料停在 {d.strftime('%Y/%m/%d')}，名單可能不是最新"
            print(f"✅ 成分股：{label}")
            return tickers, label, warn
        print(f"⚠️ 元大持股筆數異常（{len(tickers)} 檔），改用內建名單")
    except Exception as e:
        print(f"⚠️ 元大持股抓取失敗（{e}），改用內建名單")
    tickers, label, warn = backup_tw50_list()
    print(f"ℹ️ 成分股：{label}" + (f"｜⚠️ {warn}" if warn else ""))
    return tickers, label, warn
# =====================================================================================================


# ================= 個股 60 日統計＋全市場恐慌訊號（floor_alert.py 與 build_dashboard.py 共用，兩邊內容一致） =================
# 回測結論（backtest_tw50.py / backtest_floorcount.py，2017~2026）：
#   個股踩地板後「月線出場」勝率看似高、實際賺小賠大，因此個股不再標「可買」，只提供抱 60 日統計參考；
#   真正有用的是「很多檔同時踩地板」＝全市場恐慌。
STOCK_FWD_HOLD = 60                     # 個股統計：訊號日買進後持有的交易日數
STOCK_COST_PCT = 0.1425 * 2 + 0.3       # 個股來回成本 %：手續費買賣各 0.1425% + 證交稅 0.3%
MARKET_MIN_VALID = 30                   # 當天至少要有幾檔個股資料，家數才算數


STOCK_DIFF_TH = 1.0                     # 跟「隨便買」差距在 ±1% 內算「差不多」
STOCK_MIN_N = 5                         # 觸發不到 5 次標「樣本少」


def calc_stock_fwd(df: pd.DataFrame, signal_series: pd.Series, hold: int = STOCK_FWD_HOLD) -> dict:
    """個股：所有訊號日（不含今天）買進後抱 hold 日的勝率／平均（扣成本），
    並和「隨便買」（該股任選一天買進、抱 hold 日的平均）比較，給出結論標籤"""
    fwd = (df["Close"].shift(-hold) / df["Close"] - 1) * 100 - STOCK_COST_PCT
    sig = signal_series.fillna(False).astype(bool)
    sig.iloc[-1] = False
    hit = fwd[sig].dropna()
    base = fwd[df["MA20"].notna()].dropna()
    st = {
        "n": int(len(hit)),
        "win": round(float((hit > 0).mean() * 100), 0) if len(hit) else None,
        "avg": round(float(hit.mean()), 1) if len(hit) else None,
        "base": round(float(base.mean()), 1) if len(base) else None,
    }
    if st["n"] == 0:
        st["tag"] = "沒有紀錄"
    elif st["n"] < STOCK_MIN_N or st["base"] is None:
        st["tag"] = "樣本少"
    elif st["avg"] - st["base"] > STOCK_DIFF_TH:
        st["tag"] = "優於隨便買"
    elif st["avg"] - st["base"] < -STOCK_DIFF_TH:
        st["tag"] = "不如隨便買"
    else:
        st["tag"] = "差不多"
    return st


def stock_fwd_text(st: dict) -> str:
    """一行文字，例：優於隨便買（+7.5% vs 隨便買 +2.9%｜勝率95%｜19次）"""
    if st["n"] == 0:
        return f"沒有紀錄（過去 10 年沒發生過）"
    base = f"{st['base']:+.1f}%" if st["base"] is not None else "無資料"
    return f"{st['tag']}（{st['avg']:+.1f}% vs 隨便買 {base}｜勝率{st['win']:.0f}%｜{st['n']}次）"


def build_market_counts(hit_map: dict, strong_map: dict) -> tuple:
    """把每檔個股的「踩地板／爆量踩地板」布林序列加總成每天家數；有效檔數不足的日子設為 0"""
    if not hit_map:
        empty = pd.Series(dtype=float)
        return empty, empty
    hit_df = pd.DataFrame(hit_map).sort_index()
    valid = hit_df.notna().sum(axis=1)
    hit_cnt = hit_df.fillna(False).astype(bool).sum(axis=1).where(valid >= MARKET_MIN_VALID, 0)
    strong_cnt = (pd.DataFrame(strong_map).reindex(hit_df.index).fillna(False).astype(bool)
                  .sum(axis=1).where(valid >= MARKET_MIN_VALID, 0))
    return hit_cnt, strong_cnt
# ==============================================================================================================================


def calc_fwd_stats(df: pd.DataFrame, signal_series: pd.Series, holds: list = ETF_FWD_HOLDS) -> str:
    """0050 訊號統計（與 floor_alert.py 完全一致）：所有訊號日買進後持有 N 交易日的勝率／平均報酬（扣成本），附任意日基準"""
    valid = df["MA20"].notna()
    sig = signal_series.fillna(False).astype(bool)
    lines = []
    for h in holds:
        fwd = (df["Close"].shift(-h) / df["Close"] - 1) * 100 - COST_PCT
        base = fwd[valid].dropna()
        hit = fwd[sig & valid].dropna()
        base_txt = f"任意日 {(base > 0).mean() * 100:.0f}%/{base.mean():+.1f}%" if len(base) else "任意日 無資料"
        if len(hit) == 0:
            lines.append(f"抱{h}日：無觸發紀錄（{base_txt}）")
        else:
            lines.append(
                f"抱{h}日：勝率 {(hit > 0).mean() * 100:.0f}%、均報 {hit.mean():+.1f}%"
                f"（{len(hit)}天｜{base_txt}）"
            )
    mask = (sig & valid).reindex(df.index, fill_value=False).to_numpy()
    ev = signal_events(df.index[mask], df.index)
    if ev["days"]:
        lines.append(f"去重：{ev['days']} 天＝{ev['waves']} 波（間隔 {EVENT_GAP_DAYS} 交易日內算同一波）｜最近觸發 {ev['last']}")
    return "\n".join(lines)


EVENT_GAP_DAYS = 20   # 去重事件：與上一個訊號日相隔 ≤ 20 個交易日視為同一波（與夜盤「事件首日」同邏輯）


def signal_events(sig_dates, all_index) -> dict:
    """把訊號日去重成「波」：股災連續觸發的天數只算一波，避免只看天數誤判（網頁顯示用，不影響勝率計算）"""
    if len(sig_dates) == 0:
        return {"days": 0, "waves": 0, "last": ""}
    pos = pd.Index(all_index).get_indexer(sig_dates)
    pos = pos[pos >= 0]
    waves, prev = 0, None
    for p in pos:
        if prev is None or p - prev > EVENT_GAP_DAYS:
            waves += 1
        prev = p
    return {"days": int(len(sig_dates)), "waves": waves, "last": pd.Timestamp(sig_dates[-1]).strftime("%Y/%m/%d")}


def _kd_last(df) -> float:
    """0050 最後一天的日 KD(9,3,3) K 值（夜盤區塊的參考標示用）"""
    try:
        lo = df["Low"].rolling(9).min(); hi = df["High"].rolling(9).max()
        rsv = ((df["Close"] - lo) / (hi - lo) * 100).fillna(50)
        k = 50.0
        for v in rsv.to_numpy():
            k = k * 2 / 3 + float(v) / 3
        return round(k, 1)
    except Exception:
        return None


# ================= 0050 大跌訊號（floor_alert.py 與 build_dashboard.py 共用，兩邊內容一致） =================
# 依據 backtest_alerts.py（2017~2026）：
#   大跌訊號 = 台灣 50 踩地板 ≥ SIGNAL_CNT 檔
#   強烈訊號 = 大跌訊號成立，且 0050 月線乖離 ≤ STRONG_BIAS %
SIGNAL_CNT = 25
STRONG_BIAS = -10.0
SIGNAL_HOLD = 120               # 歷史統計：隔一個交易日開盤買、抱 120 個交易日
SIGNAL_GAP = 20                 # 相隔超過 20 個交易日才算新的一波
REF_LIMIT_PCT = 1.0             # 參考委託價 = 收盤價 +1%


def signal_level(hit_cnt: int, bias: float) -> int:
    """0 = 沒有訊號、1 = 大跌訊號、2 = 強烈訊號"""
    if hit_cnt < SIGNAL_CNT:
        return 0
    return 2 if bias <= STRONG_BIAS else 1


def ref_limit_price(close: float) -> float:
    """收盤價 +1%，往下取到能掛單的價格（ETF 跳動單位：50 元以上 0.05、未滿 50 元 0.01）"""
    raw = round(close, 2) * (1 + REF_LIMIT_PCT / 100)
    tick = 0.05 if raw >= 50 else 0.01
    return round(int(raw / tick + 1e-6) * tick, 2)


def signal_history(etf_df: pd.DataFrame, hit_cnt: pd.Series) -> dict:
    """過去每一波訊號的表現（每波先取平均，再看漲跌），以及同期任意一天買的平均"""
    out = {"any": None, 1: None, 2: None, "since": ""}
    if hit_cnt.empty or not (hit_cnt > 0).any():
        return out
    cnt = hit_cnt.reindex(etf_df.index).fillna(0)
    ret = (etf_df["Close"].shift(-SIGNAL_HOLD) / etf_df["Open"] - 1) * 100
    start = hit_cnt.index[hit_cnt > 0][0]
    in_range = np.asarray(etf_df.index >= start)
    out["any"] = float(ret[in_range].mean())
    out["since"] = str(pd.Timestamp(start).year)
    base = cnt >= SIGNAL_CNT
    for lv, mask in ((1, base), (2, base & (etf_df["Bias20"] <= STRONG_BIAS))):
        buy = mask.shift(1, fill_value=False).to_numpy() & in_range      # 訊號隔一個交易日買
        waves, last = [], None
        for i in np.flatnonzero(buy):
            if last is None or i - last > SIGNAL_GAP:
                waves.append([])
            waves[-1].append(ret.iloc[i])
            last = i
        done = [float(np.mean(w)) for w in waves if not np.isnan(w).any()]
        out[lv] = {"waves": len(waves), "done": len(done), "up": sum(x > 0 for x in done),
                   "min": min(done) if done else None}
    return out


def signal_history_text(hist: dict, level: int) -> str:
    st = hist.get(max(level, 1))
    if not st or not st["done"]:
        return "歷史資料不足，暫無統計"
    if level == 0:
        return f"這個訊號很少見，{hist['since']} 年至今只有 {st['waves']} 波"
    up = "都上漲" if st["up"] == st["done"] else f"有 {st['up']} 波上漲"
    low = f"最少的一波約 {st['min']:+.0f}%"
    return f"過去 {st['done']} 波抱 {SIGNAL_HOLD} 個交易日{up}，{low}；任意一天買平均 {hist['any']:+.0f}%"
# ==============================================================================================================================


# ================= 台指期夜盤歷史（期交所盤後資料，給網頁夜盤區塊判斷「同一波下跌」用） =================
# 期交所「期貨每日交易行情」：盤後時段標在「所屬的下一個交易日」（T 日盤後 = T-1 15:00 ~ T 05:00）
# 夜盤漲跌% = T 日盤後收盤 ÷ 同合約 T-1 日盤結算價 − 1（與 backtest_night2.py 定義相同）
# 歷史記錄 night_history.json：先讀回「已發佈網站」上的舊檔，再合併最近約 20 天的新資料（某天失敗下次會自動補回）
TAIFEX_DOWN_URL = "https://www.taifex.com.tw/cht/3/futDataDown"
NIGHT_HISTORY_URL = "https://chungyitsai75.github.io/tw50-floor-dashboard/night_history.json"
NIGHT_HISTORY_FILE = "night_history.json"
NIGHT_KEEP = 40                 # 保留最近 40 個交易日
NIGHT_SIG = -1.5                # 夜盤大跌門檻 %
NIGHT_HEAVY = -2.0              # 夜盤重挫門檻 %
NIGHT_EVENT_DAYS = 20           # 事件首日起算 20 個交易日內算「同一波下跌」


def _taifex_tx_recent(days: int = 20) -> list:
    """向期交所下載最近 days 個日曆天的台指期（TX）行情，算出每天的夜盤漲跌"""
    import io
    import time as _time
    import urllib.parse
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    start = today - pd.Timedelta(days=days)
    data = urllib.parse.urlencode({
        "down_type": "1", "commodity_id": "TX", "commodity_id2": "",
        "queryStartDate": start.strftime("%Y/%m/%d"), "queryEndDate": today.strftime("%Y/%m/%d"),
    }).encode()
    raw = None
    for k in range(3):
        try:
            req = _twse_urlreq.Request(TAIFEX_DOWN_URL, data=data, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36",
                "Referer": "https://www.taifex.com.tw/cht/3/futDailyMarketView"})
            with _twse_urlreq.urlopen(req, timeout=20) as r:
                raw = r.read()
            break
        except Exception as e:
            print(f"⚠️ 期交所夜盤資料下載失敗（第 {k + 1} 次）：{e}")
            _time.sleep(3)
    if raw is None:
        return []
    txt = raw.decode("cp950", errors="replace")
    df = pd.read_csv(io.StringIO(txt), dtype=str, index_col=False)
    df.columns = [c.strip() for c in df.columns]
    if "交易時段" not in df.columns:
        raise RuntimeError("期交所回傳格式不符：" + txt[:120])
    df = df[df["契約"].astype(str).str.strip() == "TX"].copy()
    df["到期"] = df["到期月份(週別)"].astype(str).str.strip()
    df = df[df["到期"].str.fullmatch(r"\d{6}")]
    df["日期"] = pd.to_datetime(df["交易日期"].astype(str).str.strip(), format="%Y/%m/%d", errors="coerce")
    df["時段"] = df["交易時段"].astype(str).str.strip()
    for c in ("收盤價", "結算價", "成交量"):
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    day = df[df["時段"] == "一般"]
    night = df[(df["時段"] == "盤後") & (df["成交量"] > 0)].dropna(subset=["收盤價"])
    days = sorted(day["日期"].dropna().unique())
    settle = day.set_index(["日期", "到期"])["結算價"]
    rows = []
    for d, g in night.groupby("日期"):
        prev = [x for x in days if x < d]
        if not prev:
            continue
        p = prev[-1]
        best = g.sort_values("成交量", ascending=False).iloc[0]
        base = settle.get((p, best["到期"]), np.nan)
        if not np.isfinite(base) or base <= 0:
            continue
        rows.append({"date": d.strftime("%Y%m%d"), "prev": pd.Timestamp(p).strftime("%Y%m%d"),
                     "contract": best["到期"], "settle_prev": float(base), "close": float(best["收盤價"]),
                     "pct": round((float(best["收盤價"]) / float(base) - 1) * 100, 3)})
    return rows


def fetch_night_history() -> tuple:
    """回傳 (夜盤歷史 list（舊→新）, 狀態說明)；並把合併後的結果寫成 night_history.json 一起發佈"""
    old = []
    try:
        req = _twse_urlreq.Request(NIGHT_HISTORY_URL + f"?t={int(datetime.now().timestamp())}", headers={"User-Agent": "Mozilla/5.0"})
        with _twse_urlreq.urlopen(req, timeout=15) as r:
            old = json.loads(r.read().decode("utf-8")).get("rows", [])
    except Exception as e:
        print(f"ℹ️ 讀不到已發佈的 night_history.json（第一次執行屬正常）：{e}")
    try:
        new = _taifex_tx_recent(20)
        note = "期交所" if new else ""
    except Exception as e:
        print(f"⚠️ 期交所夜盤資料解析失敗：{e}")
        new, note = [], ""
    merged = {r["date"]: r for r in old}
    merged.update({r["date"]: r for r in new})
    rows = [merged[k] for k in sorted(merged)][-NIGHT_KEEP:]
    if not new:
        note = "期交所暫時無法取得，沿用前次資料" if rows else ""
    try:
        with open(NIGHT_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump({"updated": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M"),
                       "rows": rows}, f, ensure_ascii=False, indent=1)
    except Exception as e:
        print(f"⚠️ 寫入 night_history.json 失敗：{e}")
    print(f"✅ 夜盤歷史：{len(rows)} 天（{note or '無資料'}）")
    return rows, note


def night_event(rows: list) -> dict:
    """事件首日：由舊往新掃描，夜盤 ≤ −1.5% 且距目前事件首日已超過 20 個交易日（或還沒有事件）才算新事件"""
    start_i, last_sig = None, None
    for i, r in enumerate(rows):
        if r["pct"] <= NIGHT_SIG:
            last_sig = i
            if start_i is None or i - start_i >= NIGHT_EVENT_DAYS:
                start_i = i
    if start_i is None:
        return {}
    return {"start": rows[start_i]["date"], "start_pct": rows[start_i]["pct"],
            "last": rows[last_sig]["date"], "last_pct": rows[last_sig]["pct"],
            "days_since_start": len(rows) - start_i}       # 首日當天算第 1 個交易日
# ==============================================================================================================


def fetch_0050():
    df = yf.download(ETF_TICKER, period=ETF_PERIOD, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty or "Close" not in df.columns:
        raise ValueError(f"Yahoo Finance 沒有回傳 {ETF_TICKER} 的資料（可能暫時連不上），本次不更新網頁，前一版網頁維持不變")

    # Yahoo 台股資料偶爾會少一天：先用證交所官方資料補齊，再檢查是否仍有缺漏（與 floor_alert.py 一致）
    df, data_note, twse_ok, official_days = patch_with_twse(df, "0050")
    missing_days = find_missing_days(df.index, official_days if twse_ok else None)
    missing_str = "、".join(d.strftime("%m/%d") for d in missing_days)
    print(f"ℹ️ 0050 資料：{data_note}" + (f"｜⚠️ 仍缺 {missing_str}" if missing_days else ""))

    df["MA20"] = df["Close"].rolling(20).mean()
    df["STD20"] = df["Close"].rolling(20).std(ddof=0).replace(0, np.nan)
    df["BB_Upper"] = df["MA20"] + 2 * df["STD20"]
    df["BB_Lower"] = df["MA20"] - 2 * df["STD20"]
    df["Bias20"] = (df["Close"] - df["MA20"]) / df["MA20"] * 100
    df["BB_Pos"] = ((df["Close"] - df["MA20"]) / (2 * df["STD20"])) * 10

    # 固定地板線：MA20 * (1 - 4.89%)
    df["Floor_Price"] = df["MA20"] * (1 + ETF_FLOOR_THRESHOLD / 100)

    # 量比分母：前 20 日均量（不含當天），與 floor_alert.py 一致
    df["Vol_Lots"] = df["Volume"] / 1000.0
    df["Vol_MA20"] = df["Vol_Lots"].rolling(20).mean().shift(1).replace(0, np.nan)
    df["Vol_Ratio"] = df["Vol_Lots"] / df["Vol_MA20"]
    df["Pct"] = df["Close"].pct_change() * 100

    # 近 10 年訊號統計（與 floor_alert.py 完全一致）
    not_limit_down_all = df["Pct"] > -9.5
    extreme_sig_all = (
        (df["Bias20"] <= ETF_FLOOR_THRESHOLD)
        & (df["BB_Pos"] <= ETF_BB_POS_THRESHOLD)
        & (df["Vol_Ratio"] >= VOL_MULTIPLIER)
        & not_limit_down_all
    )
    trial_sig_all = (
        (df["Bias20"] <= ETF_FLOOR_THRESHOLD)
        & (df["Vol_Ratio"] >= TRIAL_VOL_MULTIPLIER)
        & (~extreme_sig_all)
        & not_limit_down_all
    )
    extreme_win_str = calc_fwd_stats(df, extreme_sig_all)
    trial_win_str = calc_fwd_stats(df, trial_sig_all)

    # 圖表顯示最近 5 年（約 1250 個交易日），維持手機與網頁流暢度
    # 只排除指標還算不出來的前段資料，不因其他欄位缺值就整列刪掉最新一天
    df_valid = df.dropna(subset=["Close", "MA20", "STD20", "Vol_MA20"]).tail(1250).copy()
    latest = df_valid.iloc[-1]

    extreme_df = df_valid[extreme_sig_all.reindex(df_valid.index, fill_value=False)]
    trial_df = df_valid[trial_sig_all.reindex(df_valid.index, fill_value=False)]

    close = float(latest["Close"])
    ma20 = float(latest["MA20"])
    floor_p = float(latest["Floor_Price"])
    bb_low = float(latest["BB_Lower"])
    target_p = min(floor_p, bb_low)
    bias = float(latest["Bias20"])
    bb_pos = float(latest["BB_Pos"])
    vol_lots = float(latest["Vol_Lots"])
    vol_ma20 = float(latest["Vol_MA20"])
    vol_ratio = float(latest["Vol_Ratio"])
    pct = float(latest["Pct"])

    is_bias_hit = bias <= ETF_FLOOR_THRESHOLD
    is_bb_hit = bb_pos <= ETF_BB_POS_THRESHOLD
    is_vol_extreme = vol_ratio >= VOL_MULTIPLIER
    is_vol_trial = vol_ratio >= TRIAL_VOL_MULTIPLIER
    is_limit_down = pct <= -9.5

    if is_bias_hit and is_bb_hit and is_vol_extreme:
        if is_limit_down:
            status_text, status_cls = "⚠️ 疑似跌停", "badge-amber"
        else:
            status_text, status_cls = f"🔴 地板＋下軌＋{VOL_MULTIPLIER} 倍爆量同時成立（紅 ▲）", "badge-red"
    elif is_bias_hit and is_bb_hit and not is_limit_down:
        # 已到下軌價但量不足
        status_text, status_cls = f"🟡 已到下軌價，未爆量（量比 {vol_ratio:.2f}x，門檻 {VOL_MULTIPLIER}x）", "badge-amber"
    elif is_bias_hit and is_vol_trial:
        if is_limit_down:
            status_text, status_cls = "⚠️ 疑似跌停", "badge-amber"
        else:
            status_text, status_cls = f"🟡 踩地板＋{TRIAL_VOL_MULTIPLIER} 倍出量（橘 ●）", "badge-amber"
    elif is_bias_hit:
        status_text, status_cls = f"🟡 已踩地板線，量能未達 {TRIAL_VOL_MULTIPLIER} 倍", "badge-amber"
    else:
        diff = close - floor_p
        status_text = f"⚪ 未達地板線（還差 {diff:.2f} 元）"
        status_cls = "badge-gray"

    chart_data = {
        "dates": [d.strftime("%Y-%m-%d") for d in df_valid.index],
        "close": [round(float(x), 2) for x in df_valid["Close"]],
        "ma20": [round(float(x), 2) for x in df_valid["MA20"]],
        "floor": [round(float(x), 2) for x in df_valid["Floor_Price"]],
        "bb_upper": [round(float(x), 2) for x in df_valid["BB_Upper"]],
        "bb_lower": [round(float(x), 2) for x in df_valid["BB_Lower"]],
        "vol": [round(float(x)) for x in df_valid["Vol_Lots"]],
        "vol_ma20": [round(float(x)) for x in df_valid["Vol_MA20"]],
        "extreme_dates": [d.strftime("%Y-%m-%d") for d in extreme_df.index],
        "extreme_prices": [round(float(x), 2) for x in extreme_df["Close"]],
        "trial_dates": [d.strftime("%Y-%m-%d") for d in trial_df.index],
        "trial_prices": [round(float(x), 2) for x in trial_df["Close"]],
    }

    summary = {
        "date": df_valid.index[-1].strftime("%Y-%m-%d"),
        "close": round(close, 2),
        "pct": round(pct, 2),
        "ma20": round(ma20, 2),
        "bias": round(bias, 2),
        "floor_threshold": round(ETF_FLOOR_THRESHOLD, 2),
        "floor_p": round(floor_p, 2),
        "bb_pos": round(bb_pos, 2),
        "target_p": round(target_p, 2),
        "vol_lots": round(vol_lots),
        "vol_ma20": round(vol_ma20),
        "vol_ratio": round(vol_ratio, 2),
        "status_text": status_text,
        "status_cls": status_cls,
        "extreme_count_5y": len(extreme_df),
        "trial_count_5y": len(trial_df),
        "extreme_win_str": extreme_win_str,
        "trial_win_str": trial_win_str,
        "data_note": data_note,
        "missing_str": missing_str,
        "df": df,                        # 算全市場恐慌訊號的歷史表現用
        "official_days": official_days if twse_ok else None,
        # 盤中即時估算用：最近 20 天收盤（含日期），網頁端用「前 19 天 + 即時價」估今天月線
        "recent_closes": [round(float(x), 4) for x in df["Close"].dropna().tail(20)],
        "k_last": _kd_last(df),
        "recent_dates": [d.strftime("%Y%m%d") for d in df["Close"].dropna().tail(20).index],
    }
    return summary, chart_data


def fetch_tw50(official_days: set = None):
    tw50_dict, source_label, list_warn = fetch_tw50_list()
    tickers_list = list(tw50_dict.keys())
    data = yf.download(
        tickers_list, period=STOCK_SCAN_PERIOD, interval="1d",
        auto_adjust=True, group_by="ticker", threads=True, progress=False
    )
    stock_missing = find_missing_days(data.dropna(how="all").index, official_days)
    stock_missing_str = "、".join(d.strftime("%m/%d") for d in stock_missing)

    rows = []
    failed_tickers = []
    hit_map, strong_map = {}, {}     # 每檔每天是否踩地板／爆量踩地板（算全市場家數歷史用）

    for ticker in tickers_list:
        code = ticker.replace(".TW", "")
        name = tw50_dict[ticker]
        try:
            df = data[ticker].dropna(subset=["Close", "Volume"]).copy()
            if len(df) < 60:
                failed_tickers.append(f"{code} {name} (資料不足)")
                continue

            df["MA20"] = df["Close"].rolling(20).mean()
            df["STD20"] = df["Close"].rolling(20).std(ddof=0).replace(0, np.nan)
            df["Bias20"] = (df["Close"] - df["MA20"]) / df["MA20"] * 100
            df["BB_Pos"] = ((df["Close"] - df["MA20"]) / (2 * df["STD20"])) * 10

            # 量比分母：前 20 日均量（不含當天），與 floor_alert.py 一致
            df["Vol_Lots"] = df["Volume"] / 1000.0
            df["Vol_MA20"] = df["Vol_Lots"].rolling(20).mean().shift(1).replace(0, np.nan)
            df["Vol_Ratio"] = df["Vol_Lots"] / df["Vol_MA20"]
            df["Pct"] = df["Close"].pct_change() * 100

            # 個股地板線：滾動近 250 日（含當天，最低樣本數 20），與 floor_alert.py 完全一致
            rolling_floor = (
                df["Bias20"]
                .where(df["Bias20"] < 0)
                .rolling(window=STOCK_ROLLING_DAYS, min_periods=MIN_NEG_SAMPLES)
                .quantile(QUANTILE_LEVEL)
            )
            floor_valid = rolling_floor.notna()
            on_floor = df["Bias20"] <= rolling_floor
            hit_map[ticker] = on_floor.where(floor_valid)
            strong_map[ticker] = (on_floor & (df["Vol_Ratio"] >= VOL_MULTIPLIER)).where(floor_valid)

            latest = df.iloc[-1]
            stock_floor_val = rolling_floor.iloc[-1]
            if pd.isna(latest["Vol_Ratio"]) or pd.isna(latest["Bias20"]) or pd.isna(stock_floor_val):
                failed_tickers.append(f"{code} {name} (最新指標缺值)")
                continue

            # 個股參考統計：過去所有「地板＋爆量（未跌停）」日買進、抱 60 日的表現（與 floor_alert.py 一致）
            stock_sig = (
                (df["Bias20"] <= rolling_floor)
                & (df["Vol_Ratio"] >= VOL_MULTIPLIER)
                & (df["Pct"] > -9.5)
            )

            stock_floor = float(stock_floor_val)
            bias = float(latest["Bias20"])
            vol_ratio = float(latest["Vol_Ratio"])
            pct = float(latest["Pct"])
            is_floor = bias <= stock_floor
            is_vol = vol_ratio >= VOL_MULTIPLIER
            is_limit_down = pct <= -9.5

            if is_floor and is_limit_down:
                status, st_key, prio = "⚠️ 跌停勿買", "floor", 2
            elif is_floor and is_vol:
                status, st_key, prio = "🔥 地板+爆量（參考）", "strong", 1
            elif is_floor:
                status, st_key, prio = "👀 僅踩地板", "floor", 2
            else:
                status, st_key, prio = "❌ 未達標", "normal", 3
            # 只有踩地板的股票才列統計；未達標的顯示「—」
            fwd = calc_stock_fwd(df, stock_sig) if is_floor else None

            rows.append({
                "prio": prio,
                "st_key": st_key,
                "status": status,
                "code": code,
                "name": name,
                "close": round(float(latest["Close"]), 2),
                "pct": round(pct, 2),
                "bias": round(bias, 2),
                "floor": round(stock_floor, 2),
                "bb_pos": round(float(latest["BB_Pos"]), 1),
                "vol": round(float(latest["Vol_Lots"])),
                "vol_ratio": round(vol_ratio, 2),
                "fwd": fwd,
                # 盤中排行用：近 20 日收盤（估今天月線）與最後資料日
                "closes": [round(float(v), 2) for v in df["Close"].dropna().tail(20)],
                "last_date": df.index[-1].strftime("%Y%m%d"),
            })
        except Exception:
            failed_tickers.append(f"{code} {name}")
            continue

    rows.sort(key=lambda x: (x["prio"], -x["vol_ratio"]))
    hit_cnt, strong_cnt = build_market_counts(hit_map, strong_map)
    market = {"hit_cnt": hit_cnt, "strong_cnt": strong_cnt}
    return rows, failed_tickers, source_label, stock_missing_str, list_warn, market


def generate_html(etf, chart_data, tw50_rows, failed_tickers, source_label, stock_missing_str="", list_warn="",
                  sig_hist=None, night_rows=None, night_note=""):
    tw_tz = timezone(timedelta(hours=8))
    now_tw = datetime.now(tw_tz)
    updated_at = now_tw.strftime("%Y-%m-%d %H:%M (台北時間)")
    updated_short = now_tw.strftime("%m/%d %H:%M")
    # GitHub Actions 會提供觸發來源：schedule = 排程自動、workflow_dispatch = 手動按的
    trigger_label = {
        "schedule": "排程自動",
        "workflow_dispatch": "手動執行",
    }.get(os.environ.get("GITHUB_EVENT_NAME", ""), "本機執行")

    strong_cnt = sum(1 for r in tw50_rows if r["st_key"] == "strong")
    floor_cnt = sum(1 for r in tw50_rows if r["st_key"] == "floor")
    total_hit = strong_cnt + floor_cnt
    # 爆量踩地板家數（含跌停的爆量股，與 floor_alert.py 的 strong_hit 一致）
    vol_hit = sum(1 for r in tw50_rows if r["st_key"] != "normal" and r["vol_ratio"] >= VOL_MULTIPLIER)

    if total_hit >= SIGNAL_CNT:
        panic_text, panic_cls = f"大跌訊號成立（{total_hit} 檔踩地板，達標 {SIGNAL_CNT} 檔）", "badge-red"
    else:
        panic_text, panic_cls = f"{total_hit} 檔踩地板（達標 {SIGNAL_CNT} 檔）", "badge-gray"

    # ===== 最上方：0050 大跌訊號 =====
    sig_hist = sig_hist or {}
    level = signal_level(total_hit, etf["bias"])
    data_bad = bool(etf["missing_str"] or stock_missing_str or len(tw50_rows) < MARKET_MIN_VALID)
    if data_bad:
        sig_title, sig_cls = "資料不完整，暫不判斷", "sig-na"
    else:
        sig_title, sig_cls = (("沒有大跌訊號", "sig-0"), ("大跌訊號出現", "sig-1"), ("強烈大跌訊號", "sig-2"))[level]
    if level > 0 and not data_bad:
        price_label, price_val = "參考委託價（下一個交易日）", f"{ref_limit_price(etf['close']):.2f}"
        price_sub = f"收盤 {etf['close']:.2f} +{REF_LIMIT_PCT:.0f}%，不保證買得到"
    else:
        price_label, price_val = "地板價", f"{etf['floor_p']:.2f}"
        gap_pct = (1 - etf["floor_p"] / etf["close"]) * 100
        price_sub = (f"收盤 {etf['close']:.2f}，再跌約 {gap_pct:.1f}% 會到" if gap_pct > 0
                     else f"收盤 {etf['close']:.2f}，已低於地板價")
    sig_hist_txt = "" if data_bad else signal_history_text(sig_hist, level)
    sig_date = f"{int(etf['date'][5:7])}/{int(etf['date'][8:10])} 收盤"
    k_txt = "--" if etf.get("k_last") is None else f"{etf['k_last']:.1f}"
    bar_w = min(100, total_hit / max(len(tw50_rows), 1) * 100)
    bar_mark = min(100, SIGNAL_CNT / max(len(tw50_rows), 1) * 100)

    data_warn_html = ""
    if etf["missing_str"]:
        data_warn_html += f'<div class="warn-box">⚠️ 0050 資料缺 {etf["missing_str"]}，以下數值可能不準。</div>'
    if list_warn:
        data_warn_html += f'<div class="warn-box">⚠️ {list_warn}</div>'
    if stock_missing_str:
        data_warn_html += f'<div class="warn-box">⚠️ 個股資料缺 {stock_missing_str}，個股判斷可能不準。</div>'

    failed_html = ""
    if failed_tickers:
        failed_str = "、".join(failed_tickers)
        failed_html = f'<div class="warn-box">⚠️ 本次有 {len(failed_tickers)} 檔抓取失敗（未列入下表）：{failed_str}</div>'

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>台股地板股 & 量能監控儀表板</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --navy: #1e3a5f; --bg: #f4f6f9; --card: #ffffff;
      --text: #1e293b; --muted: #64748b; --border: #e2e8f0;
      --red-bg: #fde8e8; --red-txt: #9b1c1c;
      --amber-bg: #fef3c7; --amber-txt: #92400e;
      --green-bg: #def7ec; --green-txt: #03543f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Microsoft JhengHei", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    header {{
      background: var(--navy); color: #fff; padding: 18px 20px;
    }}
    header h1 {{ margin: 0; font-size: 1.3rem; }}
    header p {{ margin: 4px 0 0; font-size: 0.85rem; opacity: 0.85; }}
    .fresh-bar {{
      margin: 0 0 12px; padding: 10px 14px; border-radius: 10px;
      font-size: 0.9rem; font-weight: 600; display: none;
    }}
    .fresh-ok {{ display: block; background: var(--green-bg); color: var(--green-txt); }}
    .fresh-stale {{ display: block; background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }}
    .live {{
      display: none; border: 1px dashed #94a3b8; border-radius: 10px; padding: 10px 14px;
      margin: 0 0 12px; background: #f8fafc;
    }}
    .live-head {{ font-size: 0.8rem; color: var(--muted); margin-bottom: 6px; }}
    .live-row {{ display: flex; flex-wrap: wrap; gap: 6px 22px; align-items: baseline; }}
    .live-price {{ font-size: 1.5rem; font-weight: 700; }}
    .live-item {{ font-size: 0.88rem; }}
    .live-item b {{ font-weight: 700; }}
    .container {{ max-width: 1120px; margin: 16px auto; padding: 0 14px 40px; }}
    .card {{
      background: var(--card); border-radius: 12px; padding: 16px;
      margin-bottom: 16px; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
      border: 1px solid var(--border);
    }}
    .card-title {{ font-size: 1.05rem; font-weight: 700; margin: 0 0 12px; color: var(--navy); }}
    .badge {{
      display: inline-block; padding: 6px 12px; border-radius: 8px;
      font-weight: 700; font-size: 0.92rem; margin-bottom: 10px;
    }}
    .badge-red {{ background: var(--red-bg); color: var(--red-txt); }}
    .badge-amber {{ background: var(--amber-bg); color: var(--amber-txt); }}
    .badge-green {{ background: var(--green-bg); color: var(--green-txt); }}
    .badge-gray {{ background: #e2e8f0; color: #334155; }}
    .rule-box {{
      background: #f8fafc; border-left: 4px solid var(--navy); border-radius: 6px;
      padding: 8px 12px; margin-bottom: 12px; font-size: 0.84rem; color: #334155;
    }}
    .rule-box > span {{ display: block; margin: 3px 0; }}
    .warn-box {{
      background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
      border-radius: 8px; padding: 8px 12px; margin-bottom: 12px; font-size: 0.84rem;
    }}
    .grid {{ display: grid; gap: 10px; }}
    .grid-5 {{ grid-template-columns: repeat(5, 1fr); }}
    .grid-2 {{ grid-template-columns: repeat(2, 1fr); margin-top: 10px; }}
    .kpi {{
      background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    }}
    .kpi-trial {{ background: #fff7ed; border-color: #fed7aa; }}
    .kpi-extreme {{ background: #fef2f2; border-color: #fecaca; }}
    .kpi-label {{ font-size: 0.78rem; color: var(--muted); }}
    .kpi-val {{ font-size: 1.25rem; font-weight: 700; margin-top: 2px; white-space: nowrap; }}
    .kpi-sub {{ font-size: 0.76rem; color: var(--muted); margin-top: 4px; line-height: 1.45; }}
    .kpi-price {{ display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; }}
    .kpi-price .kpi-val {{ font-size: 1.6rem; }}
    .up {{ color: #dc2626; }} .down {{ color: #16a34a; }}
    td.fwd {{ text-align: left; }}
    .live.night {{ background: #f5f3ff; border-color: #ddd6fe; margin-top: 8px; display: none; }}
    .night-state {{ font-weight: 700; margin: 4px 0 6px; font-size: 1rem; }}
    .mover-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }}
    .mover-grid h4 {{ margin: 0 0 6px; font-size: 0.95rem; }}
    .mover-grid table {{ width: 100%; min-width: 0; }}
    .mover-grid td, .mover-grid th {{ padding: 6px 6px; }}
    .mover-sum {{ font-size: 0.9rem; margin: 4px 0 10px; }}
    .mover-sum b {{ font-size: 1.05rem; }}
    .floor-hit {{ color: #dc2626; font-weight: 700; }}
    th.fwd-th {{ text-align: left; cursor: help; }}
    th.fwd-th span {{ border-bottom: 1px dotted #94a3b8; }}
    .fwd-sub {{ font-size: 0.78rem; color: #64748b; margin-top: 2px; }}
    .tag {{ display: inline-block; font-size: 0.78rem; padding: 1px 8px; border-radius: 6px; }}
    .tag-good {{ background: #fee2e2; color: #b91c1c; }}
    .tag-bad {{ background: #dcfce7; color: #15803d; }}
    .tag-na {{ background: #f1f5f9; color: #475569; border: 1px solid #e2e8f0; }}
    .muted {{ color: #94a3b8; }}
    .sig-top {{ display: flex; justify-content: space-between; align-items: center; gap: 4px 16px; flex-wrap: wrap; }}
    .sig-note {{ font-size: 0.82rem; color: var(--muted); line-height: 1.7; }}
    .sig-head {{ margin: 10px 0 14px; padding: 14px 16px; border-radius: 10px; font-size: 1.45rem; font-weight: 700; }}
    .sig-0 {{ background: var(--green-bg); color: var(--green-txt); }}
    .sig-1 {{ background: var(--amber-bg); color: var(--amber-txt); }}
    .sig-2 {{ background: var(--red-bg); color: var(--red-txt); }}
    .sig-na {{ background: #e2e8f0; color: #334155; }}
    .sig-big {{ font-size: 1.7rem; font-weight: 700; }}
    .sig-track {{ position: relative; height: 14px; border-radius: 7px; background: #e2e8f0; margin: 10px 0 6px; }}
    .sig-fill {{ height: 14px; border-radius: 7px; background: #16a34a; }}
    .sig-fill.sig-1 {{ background: #f59e0b; }} .sig-fill.sig-2 {{ background: #dc2626; }} .sig-fill.sig-na {{ background: #94a3b8; }}
    .sig-mark {{ position: absolute; top: -5px; height: 24px; border-left: 3px solid var(--navy); }}
    .sig-goal {{ position: relative; height: 20px; font-size: 0.8rem; color: var(--navy); }}
    .sig-goal span {{ position: absolute; transform: translateX(-50%); white-space: nowrap; }}
    .sig-price {{ border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; margin: 12px 0; }}
    .sig-ref {{ display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 0.84rem; color: #475569; border-top: 1px solid var(--border); margin-top: 10px; padding-top: 10px; }}
    #chart {{ width: 100%; height: 460px; }}
    .controls {{
      display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center;
    }}
    .range-bar {{ display: flex; gap: 6px; margin: 0 0 6px; flex-wrap: wrap; }}
    .rbtn {{
      border: 1px solid var(--border); background: #f1f5f9; color: var(--text);
      padding: 4px 12px; border-radius: 6px; cursor: pointer; font-size: 0.82rem;
    }}
    .rbtn.active {{ background: var(--navy); color: #fff; border-color: var(--navy); }}
    .btn {{
      border: 1px solid var(--border); background: #fff; color: var(--text);
      padding: 6px 12px; border-radius: 20px; cursor: pointer; font-size: 0.85rem; font-weight: 600;
    }}
    .btn.active {{ background: var(--navy); color: #fff; border-color: var(--navy); }}
    .search-input {{
      margin-left: auto; padding: 6px 12px; border: 1px solid var(--border);
      border-radius: 8px; font-size: 0.85rem; min-width: 160px;
    }}
    .table-wrap {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; min-width: 720px; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
    th {{ background: #f1f5f9; color: var(--navy); font-weight: 700; position: sticky; top: 0; }}
    th:nth-child(-n+3), td:nth-child(-n+3) {{ text-align: center; }}
    tr.row-strong {{ background: var(--red-bg); color: var(--red-txt); font-weight: 700; }}
    tr.row-floor {{ background: var(--amber-bg); color: var(--amber-txt); font-weight: 600; }}
    @media (max-width: 900px) {{
      .grid-5 {{ grid-template-columns: repeat(3, 1fr); }}
    }}
    @media (max-width: 640px) {{
      .grid-5 {{ grid-template-columns: repeat(2, 1fr); }}
      .grid-5 .kpi:last-child {{ grid-column: span 2; }}
      .grid-2 {{ grid-template-columns: 1fr; }}
      #chart {{ height: 380px; }}
      .search-input {{ margin-left: 0; width: 100%; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>📊 台股「地板股 + 布林通道 + 量能」盤後儀表板</h1>
    <p>資料基準日：{etf['date']} ｜ 網頁產生於：{updated_at} ｜ 觸發方式：{trigger_label}<br/>資料來源：{etf['data_note']}</p>
  </header>

  <div class="container">
    <div id="freshBar" class="fresh-bar"></div>
    {data_warn_html}
    <!-- 0050 大跌訊號 -->
    <div class="card" id="signalCard">
      <div class="sig-top sig-note"><span>0050 大跌訊號</span><span>{sig_date}</span></div>
      <div class="sig-head {sig_cls}">{sig_title}</div>
      <div class="sig-top"><span>台灣 50 踩地板檔數</span><span><span class="sig-big">{total_hit}</span> / {len(tw50_rows)} 檔</span></div>
      <div class="sig-track"><div class="sig-fill {sig_cls}" style="width:{bar_w:.1f}%"></div><div class="sig-mark" style="left:{bar_mark:.1f}%"></div></div>
      <div class="sig-goal"><span style="left:{bar_mark:.1f}%">達標 {SIGNAL_CNT} 檔</span></div>
      <div class="sig-top" style="margin-top:8px;"><span>0050 離月線</span><span><strong>{etf['bias']:+.1f}%</strong> <span class="sig-note">（同時低於 {STRONG_BIAS:.0f}% 為強烈）</span></span></div>
      <div class="sig-price sig-top"><div><div>{price_label}</div><div class="sig-note">{price_sub}</div></div><span class="sig-big">{price_val}</span></div>
      <div class="sig-note">{sig_hist_txt}</div>
      <div class="sig-note">歷史統計，僅供參考，不是投資建議。踩地板＝個股離月線的跌幅，已達自己近一年最深的 5%。</div>
      <div class="sig-ref"><strong>參考指標（不是訊號）</strong><span>收盤 {etf['close']:.2f}</span><span>K 值 {k_txt}</span><span>量比 {etf['vol_ratio']:.1f} 倍</span><span>爆量踩地板 {vol_hit} 檔</span><span>夜盤 <span id="sigNight">15:00 後更新</span></span></div>
    </div>

    <!-- 0050 即時報價與指標 -->
    <div class="card">
      <div class="card-title">🎯 0050 (元大台灣50) 即時報價與指標</div>
      <div class="badge {etf['status_cls']}">{etf['status_text']}</div>
      <div id="liveBox" class="live">
        <div class="live-head" id="liveHead">⏱ 盤中即時（參考，正式判斷以收盤後為準）</div>
        <div class="live-row">
          <span class="live-price" id="livePrice">--</span>
          <span class="live-item" id="liveChg"></span>
          <span class="live-item">即時乖離 <b id="liveBias">--</b></span>
          <span class="live-item">距地板價 <b id="liveFloor">--</b></span>
          <span class="live-item">距下軌價 <b id="liveAdd">--</b></span>
        </div>
      </div>
      <div id="nightBox" class="live night">
        <div class="live-head" id="nightHead">🌙 台指期夜盤（讀取中…）</div>
        <div class="night-state" id="nightState"></div>
        <div class="live-row">
          <span class="live-item">夜盤 <b id="nightPrice">--</b></span>
          <span class="live-item" id="nightChg"></span>
          <span class="live-item">0050 預估 <b id="nightEst">--</b></span>
          <span class="live-item">距下軌價 <b id="nightAdd">--</b></span>
          <span class="live-item">日 K 值 <b id="nightK">--</b></span>
        </div>
        <div class="live-head" id="nightEvent"></div>
        <div class="live-head">預估價＝0050 最新收盤 ×（1＋夜盤漲跌）。夜盤看不到週末和長假的消息，長假後請看上方 0050 即時區塊；最終以收盤資料為準。</div>
      </div>
      <div class="rule-box">
        <span><strong style="color:#dc2626;">紅 ▲：</strong>踩地板線 ({etf['floor_threshold']:.2f}%) + 破布林下軌 + 爆量 ≥ {VOL_MULTIPLIER}x</span>
        <span><strong style="color:#ea580c;">橘 ●：</strong>踩地板線 + 出量 ≥ {TRIAL_VOL_MULTIPLIER}x</span>
      </div>
      <div class="grid grid-5">
        <div class="kpi">
          <div class="kpi-label">最新收盤價</div>
          <div class="kpi-val">{etf['close']:.2f} 元</div>
          <div class="kpi-sub"><span class="{'up' if etf['pct'] > 0 else ('down' if etf['pct'] < 0 else '')}">{etf['pct']:+.2f}%</span></div>
        </div>
        <div class="kpi">
          <div class="kpi-label">月線 (20MA)</div>
          <div class="kpi-val">{etf['ma20']:.2f} 元</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">月線乖離</div>
          <div class="kpi-val">{etf['bias']:.2f}%</div>
          <div class="kpi-sub">門檻 {etf['floor_threshold']:.2f}%</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">布林位階</div>
          <div class="kpi-val">{etf['bb_pos']:.2f}</div>
          <div class="kpi-sub">門檻 {ETF_BB_POS_THRESHOLD:.0f}（下軌）</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">量比（對前20日均量）</div>
          <div class="kpi-val">{etf['vol_ratio']:.2f}x</div>
          <div class="kpi-sub">成交量 {etf['vol_lots']:,} 張</div>
        </div>
      </div>
      <div class="grid grid-2">
        <div class="kpi kpi-extreme">
          <div class="kpi-label" style="color:#b91c1c;font-weight:700;">🔺 下軌價（地板＋下軌）</div>
          <div class="kpi-price">
            <div class="kpi-val" style="color:#dc2626;">{etf['target_p']:.2f} 元</div>
            <div class="kpi-sub">紅 ▲ 另需爆量 ≥ {VOL_MULTIPLIER}x</div>
          </div>
          <div class="kpi-sub">近10年訊號後表現（扣成本）：<br/>{etf['extreme_win_str'].replace(chr(10), '<br/>')}</div>
        </div>
        <div class="kpi kpi-trial">
          <div class="kpi-label" style="color:#c2410c;font-weight:700;">🟠 地板價（月線 {etf['floor_threshold']:.2f}%）</div>
          <div class="kpi-price">
            <div class="kpi-val" style="color:#ea580c;">{etf['floor_p']:.2f} 元</div>
            <div class="kpi-sub">橘 ● 另需出量 ≥ {TRIAL_VOL_MULTIPLIER}x</div>
          </div>
          <div class="kpi-sub">近10年訊號後表現（扣成本）：<br/>{etf['trial_win_str'].replace(chr(10), '<br/>')}</div>
        </div>
      </div>
    </div>

    <!-- 雙軸互動圖表 -->
    <div class="card">
      <div class="card-title">📈 0050 量價雙軸圖 （近 5 年：紅 ▲ {etf['extreme_count_5y']} 天 ｜ 橘 ● {etf['trial_count_5y']} 天）</div>
      <div class="range-bar">
        <button class="rbtn" data-m="3" onclick="setRange(3, this)">3個月</button>
        <button class="rbtn active" data-m="12" onclick="setRange(12, this)">1年</button>
        <button class="rbtn" data-m="36" onclick="setRange(36, this)">3年</button>
        <button class="rbtn" data-m="0" onclick="setRange(0, this)">全部5年</button>
      </div>
      <div id="chart"></div>
    </div>

    <!-- 台灣 50 盤中漲跌排行（透過 Cloudflare Worker 抓證交所即時報價） -->
    <div class="card" id="moverCard" style="display:none;">
      <div class="card-title">📊 台灣 50 盤中漲跌排行（前 10 名）</div>
      <div class="live-head" id="moverHead">⏱ 讀取中…</div>
      <div class="mover-sum" id="moverSum"></div>
      <div class="mover-grid">
        <div><h4>📉 跌最多</h4><div class="table-wrap"><table><thead><tr><th>代號</th><th>名稱</th><th>現價</th><th>漲跌幅</th><th>即時乖離</th><th>地板</th></tr></thead><tbody id="moverDown"></tbody></table></div></div>
        <div><h4>📈 漲最多</h4><div class="table-wrap"><table><thead><tr><th>代號</th><th>名稱</th><th>現價</th><th>漲跌幅</th><th>即時乖離</th><th>地板</th></tr></thead><tbody id="moverUp"></tbody></table></div></div>
      </div>
      <div class="live-head" style="margin-top:8px;">即時乖離＝用前 19 日收盤＋現價估今天月線；「已到地板」＝即時乖離 ≤ 該股地板線。盤中僅供參考，正式判斷以收盤後為準。</div>
    </div>

    <!-- 台灣 50 掃描表 -->
    <div class="card">
      <div class="card-title">🔍 台灣 50 成分股地板與量能掃描（成功 {len(tw50_rows)} 檔 ｜ 名單來源：{source_label}）</div>
      <div class="badge {panic_cls}">{panic_text}</div>
      <div class="rule-box">
        <span><strong>大跌訊號：</strong>踩地板 ≥ {SIGNAL_CNT} 檔（目前爆量踩地板 {vol_hit} 檔）；同時 0050 低於月線 {abs(STRONG_BIAS):.0f}% 以上為強烈訊號</span>
        <span><strong>個股：</strong>只當參考，不是買進建議。最後一欄比較「踩地板＋爆量那幾天買進」和「隨便買」，都抱 60 天、扣成本、統計近 10 年。</span>
        <span><strong>隨便買</strong>＝這檔股票過去 10 年任選一天買進、抱 60 天的平均報酬，代表什麼都不看的一般水準。</span>
        <span><strong>標籤：</strong><span class="tag tag-good">優於隨便買</span> <span class="tag tag-bad">不如隨便買</span> 差距超過 {STOCK_DIFF_TH:.0f}%　<span class="tag tag-na">差不多</span> 差距 ±{STOCK_DIFF_TH:.0f}% 內　<span class="tag tag-na">樣本少</span> 不到 {STOCK_MIN_N} 次　<span class="tag tag-na">沒有紀錄</span></span>
      </div>
      {failed_html}
      <div class="controls">
        <button class="btn active" onclick="filterTable('all', this)">全部 ({len(tw50_rows)})</button>
        <button class="btn" onclick="filterTable('strong', this)">🔥 地板+爆量 ({strong_cnt})</button>
        <button class="btn" onclick="filterTable('floor', this)">👀 僅踩地板/跌停 ({floor_cnt})</button>
        <input id="searchBox" class="search-input" type="text" placeholder="搜尋代號或名稱..." oninput="renderTable()" />
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>訊號狀態</th><th>代號</th><th>名稱</th><th>收盤價</th>
              <th>漲跌幅</th><th>目前乖離</th><th>專屬地板(滾動250日)</th>
              <th>布林位階</th><th>成交量(張)</th><th>量比(前20日)</th><th class="fwd-th" title="隨便買＝這檔股票過去 10 年任選一天買進、抱 60 天的平均報酬"><span>踩地板後買、抱60日</span></th>
            </tr>
          </thead>
          <tbody id="tw50Body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    // ===== 資料是否為最新：用「看網頁當下」的台北時間，推算應該看到哪一天的收盤資料 =====
    (function checkFreshness() {{ try {{
      const DATA_DATE = "{etf['date']}";          // 網頁內資料的最新 K 棒日期
      const GENERATED = "{updated_short}";        // 網頁產生時間（台北）
      const READY_MIN = 17 * 60 + 30;             // 平日 17:30 後才要求看到當天資料
      const tp = new Date(Date.now() + 8 * 3600 * 1000);   // 轉成台北時間（用 UTC getter 讀）
      const fmt = d => d.toISOString().slice(0, 10);
      let expect = new Date(Date.UTC(tp.getUTCFullYear(), tp.getUTCMonth(), tp.getUTCDate()));
      const dow = expect.getUTCDay();             // 0=週日 6=週六
      const mins = tp.getUTCHours() * 60 + tp.getUTCMinutes();
      const isWeekday = dow >= 1 && dow <= 5;
      if (!(isWeekday && mins >= READY_MIN)) {{
        // 還沒到今天的更新時間（或週末）→ 往前找最近一個平日
        do {{ expect.setUTCDate(expect.getUTCDate() - 1); }}
        while (expect.getUTCDay() === 0 || expect.getUTCDay() === 6);
      }}
      const bar = document.getElementById('freshBar');
      if (DATA_DATE >= fmt(expect)) {{
        bar.className = 'fresh-bar fresh-ok';
        bar.textContent = `✅ 資料為最新（${{DATA_DATE}} 收盤，網頁產生於 ${{GENERATED}}）`;
      }} else {{
        bar.className = 'fresh-bar fresh-stale';
        bar.textContent = `⚠️ 資料可能尚未更新：目前停在 ${{DATA_DATE}} 收盤（應為 ${{fmt(expect)}}），網頁產生於 ${{GENERATED}}。若 ${{fmt(expect)}} 為國定假日可忽略。`;
      }}
    }} catch (e) {{ console.warn('freshness check failed', e); }} }})();

    // ===== 盤中即時報價（透過 Cloudflare Worker 轉接證交所）=====
    (function liveQuote() {{ try {{
      const URL_ = {json.dumps(LIVE_QUOTE_URL)};
      if (!URL_) return;
      const CLOSES = {json.dumps(etf['recent_closes'])};
      const DATES = {json.dumps(etf['recent_dates'])};
      const BIAS_TH = {ETF_FLOOR_THRESHOLD}, BB_TH = {ETF_BB_POS_THRESHOLD};
      const box = document.getElementById('liveBox');
      const $ = id => document.getElementById(id);
      box.style.display = 'block';

      function taipeiNow() {{
        const tp = new Date(Date.now() + 8 * 3600 * 1000);
        return {{ dow: tp.getUTCDay(), mins: tp.getUTCHours() * 60 + tp.getUTCMinutes() }};
      }}
      function inSession() {{
        const t = taipeiNow();
        return t.dow >= 1 && t.dow <= 5 && t.mins >= 9 * 60 && t.mins <= 13 * 60 + 35;
      }}
      function color(v) {{ return v > 0 ? '#dc2626' : (v < 0 ? '#16a34a' : 'inherit'); }}
      function gap(price, target) {{
        const d = price - target;
        return d <= 0 ? `已跌破（${{target.toFixed(2)}}）` : `還差 ${{d.toFixed(2)}} 元（${{target.toFixed(2)}}）`;
      }}

      async function update() {{
        try {{
          const r = await fetch(URL_, {{ cache: 'no-store' }});
          const q = await r.json();
          if (!q.ok || !q.price) throw new Error(q.error || 'no price');
          // 估今天月線：報價日期若已在資料裡（例如盤中手動產生網頁），就排除那一天再算
          let base = CLOSES.slice();
          if (DATES.length && DATES[DATES.length - 1] === q.date) base = base.slice(0, -1);
          const win = base.slice(-19).concat([q.price]);
          const ma = win.reduce((a, b) => a + b, 0) / win.length;
          const sd = Math.sqrt(win.reduce((a, b) => a + (b - ma) ** 2, 0) / win.length);
          const bias = (q.price - ma) / ma * 100;
          const floorP = ma * (1 + BIAS_TH / 100);
          const addP = Math.min(floorP, ma + (BB_TH / 10) * 2 * sd);
          const chg = q.prev ? (q.price / q.prev - 1) * 100 : null;
          const closed = !inSession();

          $('livePrice').textContent = q.price.toFixed(2) + ' 元';
          $('liveChg').innerHTML = chg === null ? '' :
            `<b style="color:${{color(chg)}}">${{chg > 0 ? '+' : ''}}${{chg.toFixed(2)}}%</b>`;
          $('liveBias').textContent = bias.toFixed(2) + '%';
          $('liveBias').style.color = bias <= BIAS_TH ? '#dc2626' : 'inherit';
          $('liveFloor').textContent = gap(q.price, floorP);
          $('liveAdd').textContent = gap(q.price, addP);
          const t = (q.time || '').slice(0, 5);
          const d = q.date ? `${{q.date.slice(4, 6)}}/${{q.date.slice(6, 8)}} ` : '';
          const src = q.source === 'yahoo' ? '｜來源：Yahoo 備援' : '';
          $('liveHead').textContent = (closed
            ? `⏱ 最新報價 ${{d}}${{t}}（已收盤或非交易時間，正式判斷以收盤後為準）`
            : `⏱ 盤中即時 ${{d}}${{t}}（每 30 秒更新，參考用，正式判斷以收盤後為準）`) + src;
        }} catch (e) {{
          $('liveHead').textContent = '⏱ 即時報價暫時無法取得（不影響下方盤後資料）';
        }}
      }}
      update();
      setInterval(() => {{ if (inSession()) update(); }}, 30000);
    }} catch (e) {{ console.warn('live quote failed', e); }} }})();

    // ===== 台指期夜盤（15:00 ~ 05:00 每 60 秒更新；狀態由上往下判斷）=====
    (function nightBox() {{ try {{
      const URL_ = {json.dumps(LIVE_QUOTE_URL)};
      if (!URL_) return;
      const CLOSES = {json.dumps(etf['recent_closes'])};
      const DATES = {json.dumps(etf['recent_dates'])};
      const K_LAST = {json.dumps(etf.get('k_last'))};
      const HIST = {json.dumps(night_rows or [])};
      const HIST_NOTE = {json.dumps(night_note)};
      const BIAS_TH = {ETF_FLOOR_THRESHOLD}, BB_TH = {ETF_BB_POS_THRESHOLD};
      const SIG = {NIGHT_SIG}, HEAVY = {NIGHT_HEAVY}, EVENT_DAYS = {NIGHT_EVENT_DAYS};
      const $ = id => document.getElementById(id);
      $('nightBox').style.display = 'block';
      const md = s => s ? `${{s.slice(4, 6)}}/${{s.slice(6, 8)}}` : '';
      const pctTxt = v => `<b style="color:${{v > 0 ? '#dc2626' : (v < 0 ? '#16a34a' : 'inherit')}}">${{v > 0 ? '+' : ''}}${{v.toFixed(2)}}%</b>`;
      $('nightK').textContent = K_LAST === null ? '--' : K_LAST.toFixed(1);

      function nightSession() {{
        const tp = new Date(Date.now() + 8 * 3600 * 1000);
        const m = tp.getUTCHours() * 60 + tp.getUTCMinutes(), d = tp.getUTCDay();
        return (m >= 15 * 60 && d >= 1 && d <= 5) || (m <= 5 * 60 + 5 && d >= 2 && d <= 6);
      }}

      // 事件首日：舊→新掃描；夜盤 ≤ −1.5% 且距目前首日 ≥ 20 個交易日（或還沒有事件）才開新事件
      function eventInfo(rows) {{
        let start = -1;
        rows.forEach((r, i) => {{ if (r.pct <= SIG && (start < 0 || i - start >= EVENT_DAYS)) start = i; }});
        return start < 0 ? null : {{ i: start, date: rows[start].date, pct: rows[start].pct, n: rows.length - start }};
      }}

      async function update() {{
        let q = null;
        try {{
          const r = await fetch(URL_ + (URL_.includes('?') ? '&' : '?') + 'night=1', {{ cache: 'no-store' }});
          q = await r.json();
          if (!q.ok || !q.price) throw new Error(q.error || '沒有夜盤成交');
        }} catch (e) {{
          q = null;
          $('nightHead').textContent = '🌙 夜盤即時報價暫時無法取得（' + e.message + '）';
        }}
        // 歷史＋今晚（若今晚還不在歷史裡）
        const rows = HIST.slice();
        const lastHist = rows.length ? rows[rows.length - 1].date : '';
        const liveIsNew = q && q.sdate && q.sdate >= lastHist;
        if (liveIsNew) rows.push({{ date: 'live', pct: q.pct }});
        const ev = eventInfo(rows);
        if (!HIST.length) {{
          $('nightEvent').textContent = '歷史夜盤暫時無法取得（無法判斷是否為同一波下跌）';
        }} else if (ev) {{
          const startTxt = ev.date === 'live' ? '今晚' : md(ev.date);
          $('nightEvent').textContent = (ev.n <= EVENT_DAYS
            ? `📌 同一波下跌：事件首日 ${{startTxt}}（${{ev.pct.toFixed(2)}}%），至今第 ${{ev.n}} 個交易日（20 個交易日內算同一波）`
            : `上次夜盤大跌事件首日 ${{startTxt}}（${{ev.pct.toFixed(2)}}%），已超過 20 個交易日；下一次夜盤 ≤ ${{SIG}}% 算新事件`)
            + (HIST_NOTE && HIST_NOTE !== '期交所' ? `（${{HIST_NOTE}}）` : '');
        }} else {{
          $('nightEvent').textContent = `近 ${{HIST.length}} 個交易日沒有夜盤 ≤ ${{SIG}}%`;
        }}
        if (!q) return;

        const pct = q.pct;
        const lastDate = DATES[DATES.length - 1];
        // Yahoo 收盤後會把週末／假日前那場夜盤標成「下一個交易日 05:00」→ 日期會比最新收盤晚，仍是同一場
        const ended = (q.time || '').startsWith('050000');
        const fresh = q.sdate === lastDate || (ended && q.sdate > lastDate);   // 這場夜盤是在 0050 最新收盤之後
        const sday = fresh ? lastDate : q.sdate;
        $('nightPrice').textContent = q.price.toLocaleString() + '（' + (q.contract || '近月') + '）';
        $('nightChg').innerHTML = pctTxt(pct) + ` <span style="color:#64748b">vs 日盤結算 ${{q.ref ? q.ref.toLocaleString() : '--'}}</span>`;
        const src = q.source === 'yahoo' ? '｜來源：Yahoo 備援' : '';
        const t = (q.time || '').replace(/^([0-9]{{2}})([0-9]{{2}}).*/, '$1:$2');
        $('nightHead').textContent = (nightSession()
          ? `🌙 台指期夜盤即時（${{md(sday)}} 15:00 起，報價 ${{t}}，每 60 秒更新）`
          : `🌙 最近一場夜盤（${{md(sday)}} 15:00 ~ 隔天 05:00，收在 ${{t}}）`) + src;

        if (fresh) $('sigNight').innerHTML = pctTxt(pct);
        if (!fresh) {{
          $('nightEst').textContent = '--'; $('nightAdd').textContent = '--';
          $('nightState').textContent = '⚪ 這場夜盤已反映在最新收盤裡（今晚 15:00 開始新的一場）';
          $('nightState').style.color = '#64748b';
          return;
        }}
        const est = CLOSES[CLOSES.length - 1] * (1 + pct / 100);
        const win = CLOSES.slice(-19).concat([est]);
        const ma = win.reduce((a, b) => a + b, 0) / win.length;
        const sd = Math.sqrt(win.reduce((a, b) => a + (b - ma) ** 2, 0) / win.length);
        const addP = Math.min(ma * (1 + BIAS_TH / 100), ma + (BB_TH / 10) * 2 * sd);
        const diff = (est / addP - 1) * 100;
        $('nightEst').textContent = est.toFixed(2) + ' 元';
        $('nightAdd').textContent = diff <= 0 ? `已低於（${{addP.toFixed(2)}}）` : `還差 ${{diff.toFixed(1)}}%（${{addP.toFixed(2)}}）`;

        let st, col;
        if (est <= addP) {{ st = '🔴 預估跌到下軌價'; col = '#b91c1c'; }}
        else if (pct <= HEAVY) {{ st = `🟣 夜盤重挫（≤ ${{HEAVY}}%）`; col = '#6d28d9'; }}
        else if (pct <= SIG) {{ st = `🟣 夜盤大跌（≤ ${{SIG}}%）`; col = '#7c3aed'; }}
        else if (diff < 2) {{ st = '🟠 接近下軌價（差不到 2%）'; col = '#c2410c'; }}
        else {{ st = '⚪ 平穩'; col = '#64748b'; }}
        if (pct <= SIG && K_LAST !== null) {{
          if (K_LAST < 20) st += '｜K 值低於 20';
        }}
        if (pct <= SIG && ev && ev.date !== 'live' && ev.n <= EVENT_DAYS) st += '｜同一波下跌';
        $('nightState').textContent = st; $('nightState').style.color = col;
      }}
      update();
      setInterval(() => {{ if (nightSession()) update(); }}, 60000);
    }} catch (e) {{ console.warn('night box failed', e); }} }})();

    // ===== 台灣 50 盤中漲跌排行（一次抓 50 檔即時報價）=====
    (function movers() {{ try {{
      const URL_ = {json.dumps(LIVE_QUOTE_URL)};
      const ROWS = {json.dumps([{"code": r["code"], "name": r["name"], "floor": r["floor"], "closes": r["closes"], "last_date": r["last_date"]} for r in tw50_rows], ensure_ascii=False)};
      if (!URL_ || !ROWS.length) return;
      const GOAL = {SIGNAL_CNT}, TOP = 10;
      const card = document.getElementById('moverCard');
      const $ = id => document.getElementById(id);
      card.style.display = 'block';
      const byCode = Object.fromEntries(ROWS.map(r => [r.code, r]));
      // Worker 一次最多 30 檔 → 分批送（每批 25 檔）
      const codes = ROWS.map(r => r.code), urls = [];
      for (let i = 0; i < codes.length; i += 25)
        urls.push(URL_ + (URL_.includes('?') ? '&' : '?') + 'codes=' + codes.slice(i, i + 25).join(','));
      const SRC = {{ twse: '證交所', yahoo: 'Yahoo 備援' }};

      function inSession() {{
        const tp = new Date(Date.now() + 8 * 3600 * 1000);
        const m = tp.getUTCHours() * 60 + tp.getUTCMinutes(), d = tp.getUTCDay();
        return d >= 1 && d <= 5 && m >= 9 * 60 && m <= 13 * 60 + 35;
      }}
      const clr = v => v > 0 ? '#dc2626' : (v < 0 ? '#16a34a' : 'inherit');
      const pctTxt = v => `<b style="color:${{clr(v)}}">${{v > 0 ? '+' : ''}}${{v.toFixed(2)}}%</b>`;

      function rowHtml(x) {{
        const fl = x.atFloor ? '<span class="floor-hit">已到地板</span>'
                             : `<span style="color:#64748b">差 ${{(x.bias - x.floor).toFixed(1)}}%</span>`;
        return `<tr><td>${{x.code}}</td><td>${{x.name}}</td><td>${{x.price.toFixed(2)}}</td>
          <td>${{pctTxt(x.chg)}}</td><td>${{x.bias.toFixed(2)}}%</td><td>${{fl}}</td></tr>`;
      }}

      async function update() {{
        try {{
          const parts = await Promise.all(urls.map(u => fetch(u, {{ cache: 'no-store' }}).then(r => r.json()).catch(e => ({{ ok: false, error: String(e) }}))));
          const okParts = parts.filter(js => js.ok && Array.isArray(js.quotes));
          if (!okParts.length) throw new Error(parts[0].error || 'Worker 尚未更新為多檔版本');
          const srcTxt = [...new Set(okParts.map(js => SRC[js.source] || js.source || '證交所'))].join('／');
          let date = '', time = '';
          const list = [];
          for (const q of okParts.flatMap(js => js.quotes)) {{
            const base = byCode[q.code];
            if (!base || !q.price || !q.prev) continue;
            let cl = base.closes.slice();
            if (base.last_date === q.date) cl = cl.slice(0, -1);
            const win = cl.slice(-19).concat([q.price]);
            const ma = win.reduce((a, b) => a + b, 0) / win.length;
            const bias = (q.price - ma) / ma * 100;
            list.push({{ code: q.code, name: base.name, price: q.price, chg: (q.price / q.prev - 1) * 100,
                         bias, floor: base.floor, atFloor: bias <= base.floor }});
            if ((q.date || '') + (q.time || '') > date + time) {{ date = q.date || ''; time = q.time || ''; }}
          }}
          if (!list.length) throw new Error('沒有報價');
          const down = list.slice().sort((a, b) => a.chg - b.chg).slice(0, TOP);
          const up = list.slice().sort((a, b) => b.chg - a.chg).slice(0, TOP);
          $('moverDown').innerHTML = down.map(rowHtml).join('');
          $('moverUp').innerHTML = up.map(rowHtml).join('');
          const drop5 = list.filter(x => x.chg <= -5).length;
          const floorN = list.filter(x => x.atFloor).length;
          const nUp = list.filter(x => x.chg > 0).length, nDn = list.filter(x => x.chg < 0).length;
          $('moverSum').innerHTML =
            `上漲 <b style="color:#dc2626">${{nUp}}</b> 檔｜下跌 <b style="color:#16a34a">${{nDn}}</b> 檔｜跌超過 5%：<b>${{drop5}}</b> 檔｜` +
            `盤中已到地板：<b class="${{floorN >= GOAL ? 'floor-hit' : ''}}">${{floorN}}</b> 檔` +
            (floorN >= GOAL ? `（⚠️ 盤中已達大跌訊號門檻 ${{GOAL}} 檔，收盤後確認）` : `（大跌訊號門檻 ${{GOAL}} 檔）`) +
            `｜共 ${{list.length}} 檔有報價`;
          const d = date ? `${{date.slice(4, 6)}}/${{date.slice(6, 8)}} ` : '';
          $('moverHead').textContent = (inSession()
            ? `⏱ 盤中即時 ${{d}}${{time.slice(0, 5)}}（每 30 秒更新，參考用）`
            : `⏱ 最新報價 ${{d}}${{time.slice(0, 5)}}（已收盤或非交易時間）`) + `｜來源：${{srcTxt}}`;
        }} catch (e) {{
          $('moverHead').textContent = '⏱ 盤中排行暫時無法取得（' + e.message + '），不影響下方盤後資料';
        }}
      }}
      update();
      setInterval(() => {{ if (inSession()) update(); }}, 30000);
    }} catch (e) {{ console.warn('movers failed', e); }} }})();

    const chartData = {json.dumps(chart_data, ensure_ascii=False)};
    const tw50Rows = {json.dumps(tw50_rows, ensure_ascii=False)};
    let currentFilter = 'all';

    // 預設顯示區間：最近 1 年（約 250 個交易日），可透過上方按鈕切換
    const totalDays = chartData.dates.length;
    const defaultStart = chartData.dates[Math.max(0, totalDays - 250)];
    const defaultEnd = chartData.dates[totalDays - 1];

    const traces = [
      {{
        x: chartData.dates, y: chartData.vol, name: '日成交量(張)', type: 'bar',
        marker: {{ color: 'rgba(148, 163, 184, 0.45)' }}, yaxis: 'y'
      }},
      {{
        x: chartData.dates, y: chartData.vol_ma20, name: '前20日均量(張)', type: 'scatter', mode: 'lines',
        line: {{ color: '#d97706', width: 1.5, dash: 'dot' }}, yaxis: 'y'
      }},
      {{
        x: chartData.dates, y: chartData.close, name: '0050 收盤價(右軸)', type: 'scatter', mode: 'lines',
        line: {{ color: '#1e3a5f', width: 2.2 }}, yaxis: 'y2'
      }},
      {{
        x: chartData.dates, y: chartData.ma20, name: '月線 20MA(右軸)', type: 'scatter', mode: 'lines',
        line: {{ color: '#64748b', width: 1.5, dash: 'dot' }}, yaxis: 'y2', visible: 'legendonly'
      }},
      {{
        x: chartData.dates, y: chartData.bb_upper, name: '布林上軌(右軸)', type: 'scatter', mode: 'lines',
        line: {{ color: '#16a34a', width: 1.4, dash: 'dashdot' }}, yaxis: 'y2'
      }},
      {{
        x: chartData.dates, y: chartData.bb_lower, name: '布林下軌(右軸)', type: 'scatter', mode: 'lines',
        line: {{ color: '#7c3aed', width: 1.4, dash: 'dashdot' }}, yaxis: 'y2'
      }},
      {{
        x: chartData.dates, y: chartData.floor, name: '地板線 {etf['floor_threshold']:.2f}%(右軸)', type: 'scatter', mode: 'lines',
        line: {{ color: '#dc2626', width: 1.8, dash: 'dash' }}, yaxis: 'y2'
      }},
      {{
        x: chartData.trial_dates, y: chartData.trial_prices, name: '● 地板線＋({TRIAL_VOL_MULTIPLIER}x量)', type: 'scatter', mode: 'markers',
        marker: {{ symbol: 'circle', size: 10, color: '#f97316', line: {{ color: '#ffffff', width: 1.5 }} }},
        yaxis: 'y2'
      }},
      {{
        x: chartData.extreme_dates, y: chartData.extreme_prices, name: '▲ 地板線＋下軌＋({VOL_MULTIPLIER}x量)', type: 'scatter', mode: 'markers',
        marker: {{ symbol: 'triangle-up', size: 13, color: '#dc2626', line: {{ color: '#ffffff', width: 1.5 }} }},
        yaxis: 'y2'
      }}
    ];

    const layout = {{
      margin: {{ l: 55, r: 50, t: 10, b: 40 }},
      hovermode: 'x unified',
      legend: {{ orientation: 'h', y: -0.24, x: 0.5, xanchor: 'center' }},
      yaxis: {{ title: '成交量(張)', showgrid: false }},
      yaxis2: {{ title: '股價(元)', overlaying: 'y', side: 'right', showgrid: true, gridcolor: '#f1f5f9' }},
      xaxis: {{
        tickformat: '%Y/%m',
        range: [defaultStart, defaultEnd]
      }}
    }};

    Plotly.newPlot('chart', traces, layout, {{ responsive: true, displayModeBar: false }});

    // ===== 時間區間按鈕：一律以「最後一個交易日」為終點往回推，按幾次、什麼順序都一樣 =====
    // 同時依可見區間重新縮放左右兩個 Y 軸，短區間也看得清楚
    function setRange(months, btn) {{
      const dates = chartData.dates;
      const last = dates[dates.length - 1];
      let startIdx = 0;
      if (months > 0) {{
        const d = new Date(last + 'T00:00:00Z');
        d.setUTCMonth(d.getUTCMonth() - months);
        const startStr = d.toISOString().slice(0, 10);
        startIdx = dates.findIndex(x => x >= startStr);
        if (startIdx < 0) startIdx = 0;
      }}
      const pad = new Date(last + 'T00:00:00Z'); pad.setUTCDate(pad.getUTCDate() + 2);
      const xr = [dates[startIdx], pad.toISOString().slice(0, 10)];

      const sl = a => a.slice(startIdx);
      const prices = [].concat(sl(chartData.close), sl(chartData.bb_upper), sl(chartData.bb_lower), sl(chartData.floor))
                       .filter(v => typeof v === 'number' && isFinite(v));
      const pMin = Math.min(...prices), pMax = Math.max(...prices), pPad = (pMax - pMin) * 0.06 || 1;
      const vMax = Math.max(...sl(chartData.vol).filter(v => isFinite(v)));

      Plotly.relayout('chart', {{
        'xaxis.range': xr,
        'yaxis2.range': [pMin - pPad, pMax + pPad],
        'yaxis.range': [0, vMax * 1.1],
        'xaxis.tickformat': (months > 0 && months <= 3) ? '%m/%d' : '%Y/%m',
      }});
      document.querySelectorAll('.rbtn').forEach(b => b.classList.toggle('active', b === btn));
    }}
    setRange(12, document.querySelector('.rbtn[data-m="12"]'));

    function filterTable(key, btn) {{
      currentFilter = key;
      document.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderTable();
    }}

    // 「踩地板後買、抱60日」欄：先給結論標籤，再附數字（靠左、兩行）
    function fwdCell(f) {{
      if (!f) return '<span class="muted">—</span>';
      const cls = {{'優於隨便買': 'tag-good', '不如隨便買': 'tag-bad'}}[f.tag] || 'tag-na';
      const sign = v => (v > 0 ? '+' : '') + v.toFixed(1) + '%';
      const sub = f.n === 0
        ? '過去 10 年沒發生過'
        : `均報 ${{sign(f.avg)}}（隨便買 ${{f.base === null ? '無資料' : sign(f.base)}}）｜勝率 ${{f.win.toFixed(0)}}%｜${{f.n}}次`;
      return `<span class="tag ${{cls}}">${{f.tag}}</span><div class="fwd-sub">${{sub}}</div>`;
    }}

    function renderTable() {{
      const q = document.getElementById('searchBox').value.trim().toLowerCase();
      const tbody = document.getElementById('tw50Body');
      const filtered = tw50Rows.filter(r => {{
        const matchKey = (currentFilter === 'all') || (r.st_key === currentFilter);
        const matchQ = !q || r.code.includes(q) || r.name.toLowerCase().includes(q);
        return matchKey && matchQ;
      }});

      tbody.innerHTML = filtered.map(r => {{
        const cls = r.st_key === 'strong' ? 'row-strong' : (r.st_key === 'floor' ? 'row-floor' : '');
        return `<tr class="${{cls}}">
          <td>${{r.status}}</td><td>${{r.code}}</td><td>${{r.name}}</td>
          <td>${{r.close.toFixed(2)}}</td><td>${{r.pct > 0 ? '+' : ''}}${{r.pct.toFixed(2)}}%</td>
          <td>${{r.bias.toFixed(2)}}%</td><td>${{r.floor.toFixed(2)}}%</td>
          <td>${{r.bb_pos.toFixed(1)}}</td><td>${{r.vol.toLocaleString()}}</td>
          <td>${{r.vol_ratio.toFixed(2)}}x</td><td class="fwd">${{fwdCell(r.fwd)}}</td>
        </tr>`;
      }}).join('');
    }}

    renderTable();
  </script>
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅ 互動網頁 index.html 產出完成！（成功 {len(tw50_rows)} 檔，失敗 {len(failed_tickers)} 檔）")


def main():
    etf, chart_data = fetch_0050()
    tw50_rows, failed_tickers, source_label, stock_missing_str, list_warn, market = fetch_tw50(etf["official_days"])
    night_rows, night_note = fetch_night_history()
    sig_hist = signal_history(etf["df"], market["hit_cnt"])
    generate_html(etf, chart_data, tw50_rows, failed_tickers, source_label, stock_missing_str, list_warn,
                  sig_hist, night_rows, night_note)


if __name__ == "__main__":
    main()
