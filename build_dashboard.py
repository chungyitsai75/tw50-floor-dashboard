import json
from datetime import datetime, timezone, timedelta
import yfinance as yf
import pandas as pd

# ================= 參數設定 =================
ETF_TICKER = "0050.TW"
ETF_BB_POS_THRESHOLD = -10.0   # 0050 布林位階門檻 (-10 代表下軌)
VOL_MULTIPLIER = 2.0           # 紅 ▲ 極端買點：爆量倍數門檻 (20日均量的 2.0 倍)
TRIAL_VOL_MULTIPLIER = 1.5     # 橘 ● 試單買點：出量倍數門檻 (20日均量的 1.5 倍)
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

    df_valid = df.dropna().copy()
    latest = df_valid.iloc[-1]

    # 雙層歷史買點條件（互斥，避免同日重疊）
    not_limit_down = df_valid["Pct"] > -9.5
    extreme_cond = (
        (df_valid["Bias20"] <= etf_floor_threshold)
        & (df_valid["BB_Pos"] <= ETF_BB_POS_THRESHOLD)
        & (df_valid["Vol_Ratio"] >= VOL_MULTIPLIER)
        & not_limit_down
    )
    trial_cond = (
        (df_valid["Bias20"] <= etf_floor_threshold)
        & (df_valid["Vol_Ratio"] >= TRIAL_VOL_MULTIPLIER)
        & (~extreme_cond)
        & not_limit_down
    )

    extreme_df = df_valid[extreme_cond]
    trial_df = df_valid[trial_cond]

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

    is_bias_hit = bias <= etf_floor_threshold
    is_bb_hit = bb_pos <= ETF_BB_POS_THRESHOLD
    is_vol_extreme = vol_ratio >= VOL_MULTIPLIER
    is_vol_trial = vol_ratio >= TRIAL_VOL_MULTIPLIER
    is_limit_down = pct <= -9.5

    if is_bias_hit and is_bb_hit and is_vol_extreme:
        if is_limit_down:
            status_text, status_cls = "⚠️ 疑似跌停，依紀律暫緩抄底", "badge-amber"
        else:
            status_text, status_cls = "🔺 紅 ▲ 極端買點（地板+下軌+2倍爆量，可積極進場）", "badge-red"
    elif is_bias_hit and is_vol_trial:
        if is_limit_down:
            status_text, status_cls = "⚠️ 疑似跌停，依紀律暫緩抄底", "badge-amber"
        else:
            status_text, status_cls = "🟠 橘 ● 試單買點（踩地板+1.5倍出量，可小額試單）", "badge-amber"
    elif is_bias_hit:
        status_text, status_cls = "👀 已踩地板線（量能未達 1.5 倍，先觀望等出量）", "badge-amber"
    else:
        diff = close - floor_p
        status_text = f"❌ 尚未達標（距試單買點還差 {diff:.2f} 元，建議保留現金觀望）"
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
        "floor_threshold": round(etf_floor_threshold, 2),
        "floor_p": round(floor_p, 2),
        "bb_pos": round(bb_pos, 2),
        "target_p": round(target_p, 2),
        "vol_lots": round(vol_lots),
        "vol_ma20": round(vol_ma20),
        "vol_ratio": round(vol_ratio, 2),
        "status_text": status_text,
        "status_cls": status_cls,
        "extreme_count_3y": len(extreme_df),
        "trial_count_3y": len(trial_df),
    }
    return summary, chart_data


def fetch_tw50():
    tickers_list = list(TW50_TICKERS.keys())
    data = yf.download(
        tickers_list, period=SCAN_PERIOD, interval="1d",
        auto_adjust=True, group_by="ticker", threads=True, progress=False
    )

    rows = []
    for ticker in tickers_list:
        try:
            df = data[ticker].dropna().copy()
            if len(df) < 60:
                continue

            df["MA20"] = df["Close"].rolling(20).mean()
            df["STD20"] = df["Close"].rolling(20).std(ddof=0)
            df["Bias20"] = (df["Close"] - df["MA20"]) / df["MA20"] * 100
            df["BB_Pos"] = ((df["Close"] - df["MA20"]) / (2 * df["STD20"])) * 10
            df["Vol_Lots"] = df["Volume"] / 1000
            df["Vol_MA20"] = df["Vol_Lots"].rolling(20).mean()
            df["Vol_Ratio"] = df["Vol_Lots"] / df["Vol_MA20"]
            df["Pct"] = df["Close"].pct_change() * 100

            neg_biases = df.loc[df["Bias20"] < 0, "Bias20"]
            if len(neg_biases) < 20:
                continue
            stock_floor = float(neg_biases.quantile(QUANTILE_LEVEL))

            latest = df.iloc[-1]
            bias = float(latest["Bias20"])
            vol_ratio = float(latest["Vol_Ratio"])
            is_floor = bias <= stock_floor
            is_vol = vol_ratio >= VOL_MULTIPLIER

            if is_floor and is_vol:
                status, st_key, prio = "🔥 地板+爆量", "strong", 1
            elif is_floor:
                status, st_key, prio = "👀 僅踩地板", "floor", 2
            else:
                status, st_key, prio = "❌ 未達標", "normal", 3

            rows.append({
                "prio": prio,
                "st_key": st_key,
                "status": status,
                "code": ticker.replace(".TW", ""),
                "name": TW50_TICKERS[ticker],
                "close": round(float(latest["Close"]), 2),
                "pct": round(float(latest["Pct"]), 2),
                "bias": round(bias, 2),
                "floor": round(stock_floor, 2),
                "bb_pos": round(float(latest["BB_Pos"]), 1),
                "vol": round(float(latest["Vol_Lots"])),
                "vol_ratio": round(vol_ratio, 2),
            })
        except Exception:
            continue

    rows.sort(key=lambda x: (x["prio"], -x["vol_ratio"]))
    return rows


def generate_html(etf, chart_data, tw50_rows):
    tw_tz = timezone(timedelta(hours=8))
    updated_at = datetime.now(tw_tz).strftime("%Y-%m-%d %H:%M (台北時間)")

    strong_cnt = sum(1 for r in tw50_rows if r["st_key"] == "strong")
    floor_cnt = sum(1 for r in tw50_rows if r["st_key"] == "floor")
    total_hit = strong_cnt + floor_cnt

    if total_hit >= 10:
        panic_text, panic_cls = f"🚨 全市場恐慌反彈區（{total_hit} 檔踩地板）", "badge-red"
    elif total_hit >= 5:
        panic_text, panic_cls = f"⚠️ 局部修正警戒（{total_hit} 檔踩地板）", "badge-amber"
    else:
        panic_text, panic_cls = f"✅ 市場情緒平穩（{total_hit} 檔踩地板）", "badge-green"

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
    .rule-box span {{ display: inline-block; margin-right: 14px; }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px;
    }}
    .kpi {{
      background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    }}
    .kpi-trial {{ background: #fff7ed; border-color: #fed7aa; }}
    .kpi-extreme {{ background: #fef2f2; border-color: #fecaca; }}
    .kpi-label {{ font-size: 0.78rem; color: var(--muted); }}
    .kpi-val {{ font-size: 1.12rem; font-weight: 700; margin-top: 2px; }}
    .kpi-sub {{ font-size: 0.75rem; color: var(--muted); margin-top: 2px; }}
    #chart {{ width: 100%; height: 460px; }}
    .controls {{
      display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center;
    }}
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
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; min-width: 680px; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
    th {{ background: #f1f5f9; color: var(--navy); font-weight: 700; position: sticky; top: 0; }}
    th:nth-child(-n+3), td:nth-child(-n+3) {{ text-align: center; }}
    tr.row-strong {{ background: var(--red-bg); color: var(--red-txt); font-weight: 700; }}
    tr.row-floor {{ background: var(--amber-bg); color: var(--amber-txt); font-weight: 600; }}
    @media (max-width: 640px) {{
      #chart {{ height: 380px; }}
      .search-input {{ margin-left: 0; width: 100%; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>📊 台股「地板股 + 布林通道 + 量能」盤後儀表板</h1>
    <p>資料基準日：{etf['date']} ｜ 自動更新於：{updated_at}</p>
  </header>

  <div class="container">
    <!-- 0050 即時判定（雙層買點） -->
    <div class="card">
      <div class="card-title">🎯 0050 (元大台灣50) 即時買點判定</div>
      <div class="badge {etf['status_cls']}">{etf['status_text']}</div>
      <div class="rule-box">
        <span><strong style="color:#dc2626;">紅 ▲ 極端買點：</strong>踩地板線 + 破布林下軌 + 爆量 ≥ {VOL_MULTIPLIER}x</span>
        <span><strong style="color:#ea580c;">橘 ● 試單買點：</strong>踩地板線 + 出量 ≥ {TRIAL_VOL_MULTIPLIER}x（適合第1批試單）</span>
      </div>
      <div class="grid">
        <div class="kpi"><div class="kpi-label">最新收盤價</div><div class="kpi-val">{etf['close']:.2f} 元 ({etf['pct']:+.2f}%)</div></div>
        <div class="kpi"><div class="kpi-label">月線 (20MA)</div><div class="kpi-val">{etf['ma20']:.2f} 元</div></div>
        <div class="kpi"><div class="kpi-label">月線乖離 (3年門檻 {etf['floor_threshold']:.2f}%)</div><div class="kpi-val">{etf['bias']:.2f}%</div></div>
        <div class="kpi"><div class="kpi-label">布林位階 (門檻 {ETF_BB_POS_THRESHOLD:.0f})</div><div class="kpi-val">{etf['bb_pos']:.2f}</div></div>
        <div class="kpi kpi-trial">
          <div class="kpi-label" style="color:#c2410c;font-weight:700;">🟠 試單買點價 (地板線)</div>
          <div class="kpi-val" style="color:#ea580c;">{etf['floor_p']:.2f} 元</div>
          <div class="kpi-sub">需出量 ≥ {TRIAL_VOL_MULTIPLIER}x</div>
        </div>
        <div class="kpi kpi-extreme">
          <div class="kpi-label" style="color:#b91c1c;font-weight:700;">🔺 極端買點價 (地板+下軌)</div>
          <div class="kpi-val" style="color:#dc2626;">{etf['target_p']:.2f} 元</div>
          <div class="kpi-sub">需爆量 ≥ {VOL_MULTIPLIER}x</div>
        </div>
        <div class="kpi"><div class="kpi-label">成交量 / 20日均量</div><div class="kpi-val">{etf['vol_lots']:,} 張 ({etf['vol_ratio']:.2f}x)</div></div>
      </div>
    </div>

    <!-- 雙軸互動圖表（紅 ▲ 極端買點 + 橘 ● 試單買點） -->
    <div class="card">
      <div class="card-title">📈 0050 量價雙軸圖 & 歷史買點（近 3 年：紅 ▲ 極端 {etf['extreme_count_3y']} 次 ｜ 橘 ● 試單 {etf['trial_count_3y']} 次）</div>
      <div id="chart"></div>
    </div>

    <!-- 台灣 50 掃描表 -->
    <div class="card">
      <div class="card-title">🔍 台灣 50 成分股地板與量能掃描（共 {len(tw50_rows)} 檔）</div>
      <div class="badge {panic_cls}">{panic_text} ｜ 爆量達標 {strong_cnt} 檔</div>
      <div class="controls">
        <button class="btn active" onclick="filterTable('all', this)">全部 ({len(tw50_rows)})</button>
        <button class="btn" onclick="filterTable('strong', this)">🔥 地板+爆量 ({strong_cnt})</button>
        <button class="btn" onclick="filterTable('floor', this)">👀 僅踩地板 ({floor_cnt})</button>
        <input id="searchBox" class="search-input" type="text" placeholder="搜尋代號或名稱..." oninput="renderTable()" />
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>訊號狀態</th><th>代號</th><th>名稱</th><th>收盤價</th>
              <th>漲跌幅</th><th>目前乖離</th><th>專屬地板(95%)</th>
              <th>布林位階</th><th>成交量(張)</th><th>量比(x)</th>
            </tr>
          </thead>
          <tbody id="tw50Body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const chartData = {json.dumps(chart_data, ensure_ascii=False)};
    const tw50Rows = {json.dumps(tw50_rows, ensure_ascii=False)};
    let currentFilter = 'all';

    // 預設顯示區間：最近 1 年（約 250 個交易日），可透過上方按鈕切換 3 個月或全部 3 年
    const totalDays = chartData.dates.length;
    const defaultStart = chartData.dates[Math.max(0, totalDays - 250)];
    const defaultEnd = chartData.dates[totalDays - 1];

    const traces = [
      {{
        x: chartData.dates, y: chartData.vol, name: '日成交量(張)', type: 'bar',
        marker: {{ color: 'rgba(148, 163, 184, 0.45)' }}, yaxis: 'y'
      }},
      {{
        x: chartData.dates, y: chartData.vol_ma20, name: '20日均量(張)', type: 'scatter', mode: 'lines',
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
        x: chartData.dates, y: chartData.floor, name: '地板線(右軸)', type: 'scatter', mode: 'lines',
        line: {{ color: '#dc2626', width: 1.8, dash: 'dash' }}, yaxis: 'y2'
      }},
      {{
        x: chartData.trial_dates, y: chartData.trial_prices, name: '● 試單買點(1.5x量)', type: 'scatter', mode: 'markers',
        marker: {{ symbol: 'circle', size: 10, color: '#f97316', line: {{ color: '#ffffff', width: 1.5 }} }},
        yaxis: 'y2'
      }},
      {{
        x: chartData.extreme_dates, y: chartData.extreme_prices, name: '▲ 極端買點(2x量+下軌)', type: 'scatter', mode: 'markers',
        marker: {{ symbol: 'triangle-up', size: 13, color: '#dc2626', line: {{ color: '#ffffff', width: 1.5 }} }},
        yaxis: 'y2'
      }}
    ];

    const layout = {{
      margin: {{ l: 55, r: 50, t: 35, b: 40 }},
      hovermode: 'x unified',
      legend: {{ orientation: 'h', y: -0.24, x: 0.5, xanchor: 'center' }},
      yaxis: {{ title: '成交量(張)', showgrid: false }},
      yaxis2: {{ title: '股價(元)', overlaying: 'y', side: 'right', showgrid: true, gridcolor: '#f1f5f9' }},
      xaxis: {{
        tickformat: '%Y/%m',
        range: [defaultStart, defaultEnd],
        rangeselector: {{
          buttons: [
            {{ count: 3, label: '3個月', step: 'month', stepmode: 'backward' }},
            {{ count: 1, label: '1年', step: 'year', stepmode: 'backward' }},
            {{ step: 'all', label: '全部3年' }}
          ]
        }}
      }}
    }};

    Plotly.newPlot('chart', traces, layout, {{ responsive: true, displayModeBar: false }});

    function filterTable(key, btn) {{
      currentFilter = key;
      document.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderTable();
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
          <td>${{r.vol_ratio.toFixed(2)}}x</td>
        </tr>`;
      }}).join('');
    }}

    renderTable();
  </script>
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("✅ 互動網頁 index.html 產出完成！")


def main():
    etf, chart_data = fetch_0050()
    tw50_rows = fetch_tw50()
    generate_html(etf, chart_data, tw50_rows)


if __name__ == "__main__":
    main()
