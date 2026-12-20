"""
長庚大學數位金融科技學系 · 動態理財機器人期末專題 Web Demo (Streamlit)
整合:
- 作業 1: 三維度動態投資人風險畫像 + 行為情緒 NLP + JSON 輸出
- 作業 2: 跨資產 ETF 池 (SPY/QQQ/TLT/GLD/VNQ) 風險報酬與相關性矩陣
- 作業 3: 本地快取 CSV 可重現架構與效率前緣模擬
- 作業 4 (修正版): Ledoit-Wolf 收縮 + Black-Litterman + 行為護欄約束
- 期末硬性要求: 事件驅動真實資料回測 / 嚴格可重現 SHA-256 驗證 / 完整交易紀錄 CSV
"""

from __future__ import annotations

import copy
import inspect
import json
from typing import Dict, Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import (
    CONFIG_PATH,
    CACHE_PATH,
    load_config,
    load_or_fetch_prices,
    run_full_pipeline,
)
from profiler import DEMO_PERSONAS, generate_investor_profile


# ==============================================================================
# 0. Streamlit 相容性小工具與頁面設定
# ==============================================================================
def _stretch_kw(fn) -> Dict[str, Any]:
    params = inspect.signature(fn).parameters
    if "width" in params and isinstance(params["width"].default, str):
        return {"width": "stretch"}
    return {"use_container_width": True}


st.set_page_config(
    page_title="CGU 動態理財機器人 | Dynamic Robo-Advisor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px; }
  .hero-banner {
      background: linear-gradient(135deg, #060d1f 0%, #0b1633 55%, #162a5c 100%);
      border-radius: 18px;
      padding: 1.8rem 2.2rem;
      color: #ffffff;
      border: 1px solid #1e3a8a;
      box-shadow: 0 10px 28px rgba(6, 13, 31, 0.18);
      margin-bottom: 1.2rem;
  }
  .hero-badge {
      display: inline-block;
      background: rgba(59, 130, 246, 0.22);
      border: 1px solid rgba(147, 197, 253, 0.45);
      color: #bfdbfe;
      font-size: 0.78rem;
      font-weight: 700;
      padding: 0.22rem 0.75rem;
      border-radius: 999px;
      margin-bottom: 0.55rem;
      letter-spacing: 0.04em;
  }
  .hero-title { font-size: 1.9rem; font-weight: 800; margin: 0 0 0.35rem 0; color: #f8fafc; }
  .hero-sub { font-size: 0.96rem; color: #cbd5e1; margin: 0; }
  .cgu-pill {
      display: inline-block;
      background: rgba(197, 155, 39, 0.18);
      border: 1px solid rgba(245, 197, 66, 0.5);
      color: #fcd34d;
      font-size: 0.78rem;
      font-weight: 700;
      padding: 0.25rem 0.7rem;
      border-radius: 8px;
      margin-top: 0.75rem;
  }
  .metric-card {
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 14px;
      padding: 1rem 1.15rem;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
  }
  .metric-label { font-size: 0.78rem; color: #64748b; font-weight: 600; }
  .metric-val { font-size: 1.55rem; font-weight: 800; color: #0f172a; margin-top: 0.15rem; }
  .metric-sub { font-size: 0.76rem; color: #475569; margin-top: 0.15rem; }
  .hash-strip {
      background: #0f172a;
      color: #e2e8f0;
      border-radius: 12px;
      padding: 0.65rem 1.1rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.78rem;
      margin-bottom: 1.1rem;
      border: 1px solid #334155;
  }
  .hash-ok { color: #34d399; font-weight: 700; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
  <div class="hero-badge">AI × FINANCE × HUMAN · 動態理財機器人期末專題</div>
  <h1 class="hero-title">Dynamic Robo-Advisor System</h1>
  <p class="hero-sub">整合動態投資人風險畫像 (HW1) × 跨資產 ETF 池 (HW2) × 本地可重現快取 (HW3) × Black-Litterman 滾動回測與交易稽核 (HW4)</p>
  <span class="cgu-pill">CGU · 長庚大學數位金融科技學系</span>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# 1. 載入設定與快取資料
# ==============================================================================
base_cfg = load_config(CONFIG_PATH)

@st.cache_data(show_spinner=False)
def _cached_fetch_prices(tickers_tuple, start_date: str, end_date: str, refresh_nonce: int):
    return load_or_fetch_prices(
        list(tickers_tuple),
        start_date,
        end_date,
        refresh=(refresh_nonce > 0),
    )

if "refresh_nonce" not in st.session_state:
    st.session_state["refresh_nonce"] = 0

if "persona_key" not in st.session_state:
    st.session_state["persona_key"] = base_cfg.get("default_persona", "balanced_planner")
    p0 = DEMO_PERSONAS[st.session_state["persona_key"]]
    for k, v in p0.items():
        if k != "label":
            st.session_state[f"pf_{k}"] = v


def apply_persona_callback():
    key = st.session_state["persona_selector"]
    st.session_state["persona_key"] = key
    p = DEMO_PERSONAS[key]
    for k, v in p.items():
        if k != "label":
            st.session_state[f"pf_{k}"] = v


# ==============================================================================
# 2. Sidebar: 資料快照、回測參數、Black-Litterman 觀點設定
# ==============================================================================
with st.sidebar:
    st.header("系統與回測設定")

    st.subheader("1. 投資人範本快速切換")
    st.selectbox(
        "選擇測試範本",
        options=list(DEMO_PERSONAS.keys()),
        format_func=lambda k: DEMO_PERSONAS[k]["label"],
        key="persona_selector",
        index=list(DEMO_PERSONAS.keys()).index(st.session_state["persona_key"]),
        on_change=apply_persona_callback,
    )

    st.divider()
    st.subheader("2. 真實市場資料與快取")
    cache_exists = CACHE_PATH.exists()
    st.caption(
        f"快取狀態：{'✅ 已存在 data/prices_cache.csv' if cache_exists else '⚠️ 尚未建立快取，首次執行將自動連線 Yahoo Finance 下載'}"
    )
    start_date_in = st.text_input("資料起始日 (YYYY-MM-DD)", value=base_cfg["start_date"])
    end_date_in = st.text_input("資料結束日 (不含當日)", value=base_cfg["end_date"])
    if st.button("🔄 重新從 Yahoo Finance 下載並鎖定快取"):
        st.session_state["refresh_nonce"] += 1
        _cached_fetch_prices.clear()

    st.divider()
    st.subheader("3. 回測與交易成本參數")
    initial_capital = st.number_input("初始投資本金 (USD)", min_value=10000, max_value=10_000_000, value=int(base_cfg["initial_capital"]), step=10000)
    rebal_label_map = {"M": "每月 (Monthly)", "Q": "每季 (Quarterly)", "SA": "每半年 (Semi-Annual)", "Y": "每年 (Annual)"}
    rebalance_freq = st.selectbox("再平衡頻率", options=list(rebal_label_map.keys()), format_func=lambda k: rebal_label_map[k], index=1)
    rolling_window = st.slider("滾動估計窗口 (交易日)", min_value=126, max_value=504, value=int(base_cfg["rolling_window"]), step=21)
    fee_bps = st.slider("單邊交易手續費 (bps, 10=0.10%)", min_value=0, max_value=50, value=int(round(base_cfg["fee_rate"] * 10000)), step=5)
    fractional_shares = st.toggle("允許零股交易 (Fractional Shares)", value=bool(base_cfg["fractional_shares"]))
    rf = st.slider("年化無風險利率 rf (%)", min_value=0.0, max_value=7.0, value=float(base_cfg["rf"] * 100), step=0.25) / 100.0

    st.divider()
    st.subheader("4. Black-Litterman 主觀觀點")
    tau = st.slider("先驗不確定性 τ", min_value=0.01, max_value=0.20, value=float(base_cfg["tau"]), step=0.01)
    views_cfg = copy.deepcopy(base_cfg["bl_views"])
    for idx, v in enumerate(views_cfg):
        with st.expander(v["name"], expanded=False):
            v["q"] = st.slider(f"預期超額報酬 Q ({idx+1})", min_value=-0.10, max_value=0.20, value=float(v["q"]), step=0.005, key=f"bl_q_{idx}")
            v["confidence"] = st.slider(f"信心水準 c ({idx+1})", min_value=0.10, max_value=0.95, value=float(v["confidence"]), step=0.05, key=f"bl_c_{idx}")


# ==============================================================================
# 3. 讀取真實市場資料 (支援優雅錯誤提示)
# ==============================================================================
active_cfg = copy.deepcopy(base_cfg)
active_cfg.update({
    "start_date": start_date_in.strip(),
    "end_date": end_date_in.strip(),
    "initial_capital": float(initial_capital),
    "rebalance_freq": rebalance_freq,
    "rolling_window": int(rolling_window),
    "fee_rate": fee_bps / 10000.0,
    "fractional_shares": fractional_shares,
    "rf": float(rf),
    "tau": float(tau),
    "bl_views": views_cfg,
})

try:
    with st.spinner("正在載入真實市場歷史價格資料..."):
        prices, data_info = _cached_fetch_prices(
            tuple(active_cfg["tickers"]),
            active_cfg["start_date"],
            active_cfg["end_date"],
            st.session_state["refresh_nonce"],
        )
except Exception as exc:
    st.error(f"無法載入真實市場資料：{exc}")
    st.info(
        "若於雲端伺服器發生 Yahoo Finance 限流或無網路，請先在本機執行 "
        "`python engine.py --refresh-data` 產生 `data/prices_cache.csv`，再將該 CSV 提交至 GitHub 即可實現 100% 離線可重現 Demo！"
    )
    st.stop()


# ==============================================================================
# 4. Tabs 版面
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "👤 1. 動態投資人畫像 (HW1)",
    "📊 2. 跨資產分析 (HW2)",
    "⚖️ 3. 效率前緣與最佳化 (HW3/4)",
    "📈 4. 歷史回測績效 (期末核心)",
    "🧾 5. 交易紀錄與可重現性稽核 (期末核心)",
])

# --- Tab 1: Dynamic Investor Risk Profiling ---
with tab1:
    st.subheader("三維度動態投資人風險畫像 (Dynamic Investor Risk Profiling)")
    st.caption("調整下方問卷與開放式情境題，系統會即時計算心理指標並動態映射至 Black-Litterman 的 δ 風險趨避係數與行為金融護欄約束。")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 1. 傳統風險評估 (Baseline)")
        age_opts = [20, 35, 50, 65]
        age_labels = {20: "20–29 歲", 35: "30–44 歲", 50: "45–59 歲", 65: "60 歲以上"}
        age_group = st.selectbox("年齡區間", age_opts, format_func=lambda x: age_labels[x], key="pf_age_group")

        exp_opts = [1, 2, 3, 4]
        exp_labels = {1: "新手入門 (定存/儲蓄險)", 2: "中階 (ETF/藍籌股 2-5年)", 3: "進階 (全球配置 5年以上)", 4: "專業 (衍生品/量化交易)"}
        experience = st.selectbox("投資經驗與金融知識", exp_opts, format_func=lambda x: exp_labels[x], key="pf_experience")

        goal_opts = ["preservation", "income", "growth", "aggressive"]
        goal_labels = {"preservation": "資產保本", "income": "穩健現金流", "growth": "長期資本成長", "aggressive": "最大化報酬"}
        financial_goal = st.selectbox("主要投資目標", goal_opts, format_func=lambda x: goal_labels[x], key="pf_financial_goal")

        loss_capacity = st.slider("單年最大可承受虧損 (%)", 5, 40, step=5, key="pf_loss_capacity")
        risk_tolerance = st.slider("主觀風險偏好 (1=厭惡 ~ 5=積極)", 1, 5, key="pf_risk_tolerance")

    with col_b:
        st.markdown("#### 2. 客觀財務條件 (Financial Capacity)")
        cf_labels = {1: "NT$ 10,000 以下", 2: "NT$ 10,000–30,000", 3: "NT$ 30,001–80,000", 4: "NT$ 80,000 以上"}
        monthly_cash_flow = st.selectbox("每月淨現金流", [1, 2, 3, 4], format_func=lambda x: cf_labels[x], key="pf_monthly_cash_flow")

        as_labels = {1: "NT$ 50 萬以下", 2: "NT$ 50–300 萬", 3: "NT$ 300–1,000 萬", 4: "NT$ 1,000 萬以上"}
        investable_assets = st.selectbox("可投資金融資產總額", [1, 2, 3, 4], format_func=lambda x: as_labels[x], key="pf_investable_assets")

        hz_labels = {1: "1 年以內", 2: "1–3 年", 3: "3–7 年", 4: "7 年以上"}
        time_horizon = st.selectbox("預計投資期間", [1, 2, 3, 4], format_func=lambda x: hz_labels[x], key="pf_time_horizon")

        liq_labels = {1: "1 · 無短期動用需求", 2: "2 · 少量備用 (<15%)", 3: "3 · 中度需求", 4: "4 · 隨時可能全數動用"}
        liquidity_need = st.select_slider("未來 12 個月流動性需求", options=[1, 2, 3, 4], format_func=lambda x: liq_labels[x], key="pf_liquidity_need")
        debt_ratio = st.slider("負債與還款壓力比例 (%)", 0, 70, step=10, key="pf_debt_ratio")

    st.markdown("#### 3. 行為與情緒語意評估 (NLP Keyword Engine)")
    qc1, qc2, qc3 = st.columns(3)
    with qc1:
        q_market_drop = st.text_area("情境一：一個月下跌 20% 您會怎麼做？", height=115, key="pf_q_market_drop")
    with qc2:
        q_volatility_feeling = st.text_area("情境二：近期市場波動很大，您的感受？", height=115, key="pf_q_volatility_feeling")
    with qc3:
        q_peer_fomo = st.text_area("情境三：朋友靠 AI 股賺 30%、您只有 5%？", height=115, key="pf_q_peer_fomo")

    profile_inputs = {
        "age_group": age_group,
        "experience": experience,
        "financial_goal": financial_goal,
        "loss_capacity": loss_capacity,
        "risk_tolerance": risk_tolerance,
        "monthly_cash_flow": monthly_cash_flow,
        "investable_assets": investable_assets,
        "time_horizon": time_horizon,
        "liquidity_need": liquidity_need,
        "debt_ratio": debt_ratio,
        "q_market_drop": q_market_drop,
        "q_volatility_feeling": q_volatility_feeling,
        "q_peer_fomo": q_peer_fomo,
    }
    profile = generate_investor_profile(profile_inputs, include_timestamp=True)

# 執行完整定量管線與回測 (跨分頁共用)
with st.spinner("正在執行 Ledoit-Wolf + Black-Litterman 滾動窗口回測與交易模擬..."):
    result = run_full_pipeline(prices, data_info, profile, active_cfg)

m = result["manifest"]
st.markdown(
    f"""
    <div class="hash-strip">
      資料來源: <span class="hash-ok">{data_info['source']}</span> &nbsp;|&nbsp;
      價格區間: {m['actual_price_range']} &nbsp;|&nbsp;
      回測區間: {m['backtest_range']} ({m['backtest_trading_days']} 交易日) &nbsp;|&nbsp;
      config_hash: <span class="hash-ok">{m['config_hash']}</span> &nbsp;|&nbsp;
      data_hash: <span class="hash-ok">{m['data_hash']}</span> &nbsp;|&nbsp;
      result_hash: <span class="hash-ok">{m['result_hash']}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# 回到 Tab 1 渲染動態畫像結果與雷達圖
with tab1:
    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>投資人類型 (Dynamic Type)</div><div class='metric-val'>{profile['archetype']['zh_name']}</div><div class='metric-sub'>{profile['archetype']['risk_level']}</div></div>", unsafe_allow_html=True)
    with k2:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>綜合動態風險分數</div><div class='metric-val'>{profile['composite_score']} / 100</div><div class='metric-sub'>Baseline {profile['baseline_risk_score']} | Capacity {profile['financial_capacity_score']}</div></div>", unsafe_allow_html=True)
    with k3:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>行為情緒穩定度 (NLP)</div><div class='metric-val'>{profile['behavioral_stability_score']} / 100</div><div class='metric-sub'>{profile['emotional_state']}</div></div>", unsafe_allow_html=True)
    with k4:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>BL 風險趨避係數 (δ)</div><div class='metric-val'>{profile['strategy_params']['delta']}</div><div class='metric-sub'>股票上限 {profile['strategy_params']['equity_cap']:.0%} | 防禦下限 {profile['strategy_params']['defensive_floor']:.0%}</div></div>", unsafe_allow_html=True)

    rcol1, rcol2 = st.columns([1.15, 1.0])
    with rcol1:
        radar_mode = st.radio("雷達圖檢視模式", ["綜合五維畫像", "行為情緒五指標"], horizontal=True)
        if radar_mode == "綜合五維畫像":
            cats = ["財務承擔力", "主觀風險偏好", "情緒穩定度", "投資時間視野", "行為紀律度"]
            vals = [
                profile["financial_capacity_score"],
                profile["risk_tol_score"],
                profile["behavioral_stability_score"],
                profile["horizon_score"],
                profile["discipline_score"],
            ]
            bench = [65, 60, 70, 65, 70]
            bench_name = "穩健投資人基準"
            line_color = "#1d3573"
        else:
            ind = profile["indicators"]
            cats = ["焦慮 Anxiety", "損失規避 Loss Aversion", "自信 Confidence", "從眾 Herding", "過度自信 Overconfidence"]
            vals = [ind["anxiety"], ind["loss_aversion"], ind["confidence"], ind["herding"], ind["overconfidence"]]
            bench = [60, 60, 50, 60, 60]
            bench_name = "警戒閾值"
            line_color = "#059669"

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself", name="您的動態畫像", line_color=line_color))
        fig_radar.add_trace(go.Scatterpolar(r=bench + [bench[0]], theta=cats + [cats[0]], fill="toself", name=bench_name, line=dict(color="#ef4444", dash="dash")))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), height=380, margin=dict(l=40, r=40, t=35, b=20))
        st.plotly_chart(fig_radar, **_stretch_kw(st.plotly_chart))

    with rcol2:
        st.markdown("#### AI 行為提醒與量化護欄規則")
        for a in profile["alerts"]:
            fn = {"danger": st.error, "warning": st.warning, "info": st.info, "success": st.success}.get(a["level"], st.info)
            fn(f"**{a['title']}**\n\n{a['text']}")
        st.markdown("##### 套用至 Black-Litterman 的量化約束條件")
        for note in profile["strategy_params"]["guardrail_notes"]:
            st.markdown(f"- {note}")
        st.caption(f"單一資產上限：`{profile['strategy_params']['single_cap']:.0%}` ｜ QQQ 上限：`{profile['strategy_params']['qqq_cap']:.0%}`")
        st.download_button(
            "⬇️ 下載 investor_profile.json",
            data=json.dumps(profile["payload"], ensure_ascii=False, indent=2),
            file_name=f"investor_profile_{profile['archetype']['code'].lower()}.json",
            mime="application/json",
        )


# --- Tab 2: Cross-Asset Risk & Return Analysis (HW2) ---
with tab2:
    st.subheader("跨資產 ETF 風險、報酬與相關性分析 (整合 作業2)")
    asset_sum = result["stats"]["summary"].copy()
    asset_sum["資產說明"] = [active_cfg["asset_labels"].get(t, t) for t in asset_sum.index]
    cols_order = ["資產說明", "Average Daily Return", "Annualized Return", "Daily Std Dev", "Annualized Volatility", "Sharpe Ratio"]
    st.dataframe(
        asset_sum[cols_order].style.format({
            "Average Daily Return": "{:.4%}",
            "Annualized Return": "{:.2%}",
            "Daily Std Dev": "{:.4%}",
            "Annualized Volatility": "{:.2%}",
            "Sharpe Ratio": "{:.3f}",
        }),
        **_stretch_kw(st.dataframe),
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 相關係數矩陣 (Correlation Matrix)")
        fig_corr = px.imshow(
            result["stats"]["corr"].round(3),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(height=380, margin=dict(l=20, r=20, t=25, b=20))
        st.plotly_chart(fig_corr, **_stretch_kw(st.plotly_chart))

    with c2:
        st.markdown("#### 標準化資產走勢 (起點 = 100)")
        norm_px = prices / prices.iloc[0] * 100.0
        fig_norm = px.line(norm_px, labels={"value": "指數 (基期=100)", "variable": "標的", "Date": "日期"})
        fig_norm.update_layout(height=380, margin=dict(l=20, r=20, t=25, b=20))
        st.plotly_chart(fig_norm, **_stretch_kw(st.plotly_chart))

    with st.expander("檢視年化共變異數矩陣 (Sample vs. Ledoit-Wolf 收縮估計)"):
        cv1, cv2 = st.columns(2)
        with cv1:
            st.caption("樣本共變異數矩陣 (Sample Covariance)")
            st.dataframe(result["stats"]["cov_sample"].round(5), **_stretch_kw(st.dataframe))
        with cv2:
            st.caption("Ledoit-Wolf 收縮共變異數矩陣 (Shrinkage Covariance)")
            st.dataframe(result["stats"]["cov_lw"].round(5), **_stretch_kw(st.dataframe))


# --- Tab 3: Efficient Frontier & BL Optimization (HW3 / HW4) ---
with tab3:
    st.subheader("Black-Litterman 後驗配置、MVO 比較與效率前緣模擬 (整合 作業3/4 修正版)")
    st.info(
        "技術修正說明：已修復原始作業 4 中 `yfinance` 欄位字母排序造成共變異數與 `P/Q` 錯位的風險，"
        "並改用 `config.json` 固定基準權重 `w_mkt_fixed` 取代即時 `marketCap`，徹底排除前視偏誤與重現性漏洞。"
    )

    snap = result["snapshot_df"]
    st.dataframe(
        snap.style.format("{:.2%}"),
        **_stretch_kw(st.dataframe),
    )

    oc1, oc2 = st.columns(2)
    with oc1:
        st.markdown("#### 靜態權重比較 (BL 動態 vs MVO vs 基準)")
        w_plot = snap[["Market Prior w_mkt", "MVO Weight", "BL Dynamic Weight", "Equal Weight"]].reset_index().melt(
            id_vars="index", var_name="策略", value_name="權重"
        ).rename(columns={"index": "標的"})
        fig_w = px.bar(w_plot, x="標的", y="權重", color="策略", barmode="group")
        fig_w.update_layout(yaxis_tickformat=".0%", height=400, margin=dict(l=20, r=20, t=25, b=20))
        st.plotly_chart(fig_w, **_stretch_kw(st.plotly_chart))

    with oc2:
        st.markdown("#### 效率前緣蒙地卡羅模擬 (Fixed Seed = 42)")
        ef = result["frontier_df"]
        fig_ef = px.scatter(
            ef,
            x="Volatility",
            y="Expected Return",
            color="Sharpe",
            color_continuous_scale="Viridis",
            opacity=0.55,
            labels={"Volatility": "年化波動度", "Expected Return": "預期年化總報酬"},
        )
        # 標註 BL 與 Equal Weight 位置
        cov_arr = result["stats"]["cov_lw"].values
        mu_tot = (result["mu_bl_full"] + rf).values
        for label, w_s, color, sym in [
            ("BL 動態配置", result["w_bl_full"], "#ef4444", "star"),
            ("Markowitz MVO", result["w_mvo_full"], "#f59e0b", "diamond"),
            ("Equal Weight", pd.Series(np.ones(len(active_cfg["tickers"])) / len(active_cfg["tickers"]), index=active_cfg["tickers"]), "#38bdf8", "circle"),
        ]:
            wv = w_s.values
            p_ret = float(wv @ mu_tot)
            p_vol = float(np.sqrt(wv @ cov_arr @ wv))
            fig_ef.add_trace(go.Scatter(
                x=[p_vol], y=[p_ret], mode="markers+text", name=label,
                marker=dict(size=14, color=color, symbol=sym, line=dict(color="white", width=1.5)),
                text=[label], textposition="top center",
            ))
        fig_ef.update_layout(xaxis_tickformat=".1%", yaxis_tickformat=".1%", height=400, margin=dict(l=20, r=20, t=25, b=20))
        st.plotly_chart(fig_ef, **_stretch_kw(st.plotly_chart))


# --- Tab 4: Event-Driven Backtesting Performance ---
with tab4:
    st.subheader("滾動窗口事件驅動回測績效 (Out-of-Sample Walk-Forward Backtest)")
    perf = result["perf_df"]
    bl_p = perf.loc["Black-Litterman 動態配置"]

    bk1, bk2, bk3, bk4, bk5 = st.columns(5)
    with bk1:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>BL 期末總資產</div><div class='metric-val'>${bl_p['Final Value']:,.0f}</div><div class='metric-sub'>本金 ${initial_capital:,.0f}</div></div>", unsafe_allow_html=True)
    with bk2:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>累積總報酬 / CAGR</div><div class='metric-val'>{bl_p['Total Return']:+.1%}</div><div class='metric-sub'>CAGR {bl_p['CAGR']:+.2%}</div></div>", unsafe_allow_html=True)
    with bk3:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Sharpe Ratio</div><div class='metric-val'>{bl_p['Sharpe Ratio']:.3f}</div><div class='metric-sub'>Sortino {bl_p['Sortino Ratio']:.3f}</div></div>", unsafe_allow_html=True)
    with bk4:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>最大回檔 (MDD)</div><div class='metric-val'>{bl_p['Max Drawdown']:.2%}</div><div class='metric-sub'>年化波動 {bl_p['Ann. Volatility']:.2%}</div></div>", unsafe_allow_html=True)
    with bk5:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>總交易手續費 / 筆數</div><div class='metric-val'>${bl_p['Total Fees']:,.1f}</div><div class='metric-sub'>{int(bl_p['Trade Count'])} 筆 · 換手 {bl_p['Total Turnover']:.2f}x</div></div>", unsafe_allow_html=True)

    st.markdown("#### 策略累積淨值曲線比較 (Equity Curve)")
    fig_eq = px.line(result["equity_df"], labels={"value": "投資組合價值 (USD)", "date": "日期", "variable": "策略"})
    fig_eq.update_layout(height=420, margin=dict(l=20, r=20, t=25, b=20), hovermode="x unified")
    st.plotly_chart(fig_eq, **_stretch_kw(st.plotly_chart))

    bc1, bc2 = st.columns(2)
    with bc1:
        st.markdown("#### 歷史回撤曲線 (Underwater Drawdown)")
        fig_dd = px.line(result["drawdown_df"], labels={"value": "回撤幅度", "date": "日期", "variable": "策略"})
        fig_dd.update_layout(yaxis_tickformat=".1%", height=340, margin=dict(l=20, r=20, t=25, b=20), hovermode="x unified")
        st.plotly_chart(fig_dd, **_stretch_kw(st.plotly_chart))

    with bc2:
        st.markdown("#### BL 動態配置歷次再平衡權重演變")
        wh = result["weights_hist_df"]
        if not wh.empty:
            fig_wh = px.area(wh, labels={"value": "實際權重", "date": "再平衡日", "variable": "資產"})
            fig_wh.update_layout(yaxis_tickformat=".0%", height=340, margin=dict(l=20, r=20, t=25, b=20))
            st.plotly_chart(fig_wh, **_stretch_kw(st.plotly_chart))

    st.markdown("#### 四策略績效總表")
    st.dataframe(
        perf.style.format({
            "Final Value": "${:,.2f}",
            "Total Return": "{:+.2%}",
            "CAGR": "{:+.2%}",
            "Ann. Return": "{:+.2%}",
            "Ann. Volatility": "{:.2%}",
            "Sharpe Ratio": "{:.3f}",
            "Sortino Ratio": "{:.3f}",
            "Max Drawdown": "{:.2%}",
            "Calmar Ratio": "{:.3f}",
            "Total Fees": "${:,.2f}",
            "Total Turnover": "{:.2f}x",
            "Trade Count": "{:.0f}",
        }),
        **_stretch_kw(st.dataframe),
    )


# --- Tab 5: Trading Records & Reproducibility Audit ---
with tab5:
    st.subheader("完整交易紀錄 (Trading Records) 與可重現性稽核")
    trades_df = result["trades_df"]

    tc1, tc2, tc3, tc4 = st.columns(4)
    tc1.metric("總交易筆數", f"{len(trades_df)} 筆")
    tc2.metric("買進 / 賣出", f"{(trades_df['action']=='BUY').sum()} / {(trades_df['action']=='SELL').sum()}")
    tc3.metric("總成交金額", f"${trades_df['gross_amount'].sum():,.2f}" if not trades_df.empty else "$0.00")
    tc4.metric("累計手續費", f"${trades_df['fee'].sum():,.2f}" if not trades_df.empty else "$0.00")

    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        sel_ticker = st.multiselect("篩選標的", options=active_cfg["tickers"], default=active_cfg["tickers"])
    with fcol2:
        sel_action = st.multiselect("篩選買賣方向", options=["BUY", "SELL"], default=["BUY", "SELL"])
    with fcol3:
        sel_reason = st.text_input("關鍵字搜尋原因 (例: INITIAL / Q_REBALANCE)", value="")

    filtered = trades_df.copy()
    if not filtered.empty:
        filtered = filtered[filtered["ticker"].isin(sel_ticker) & filtered["action"].isin(sel_action)]
        if sel_reason.strip():
            filtered = filtered[filtered["reason"].str.contains(sel_reason.strip(), case=False, na=False)]

    st.dataframe(filtered, **_stretch_kw(st.dataframe), height=380)

    st.markdown("#### 一鍵匯出稽核檔案 (CSV / JSON)")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button("⬇️ 交易紀錄 trades.csv", trades_df.to_csv(index=False).encode("utf-8-sig"), "trades.csv", "text/csv")
    with d2:
        st.download_button("⬇️ 淨值曲線 equity_curve.csv", result["equity_df"].to_csv().encode("utf-8-sig"), "equity_curve.csv", "text/csv")
    with d3:
        st.download_button("⬇️ 績效表 performance_summary.csv", result["perf_df"].to_csv().encode("utf-8-sig"), "performance_summary.csv", "text/csv")
    with d4:
        st.download_button(
            "⬇️ 稽核清單 manifest.json",
            json.dumps(m, ensure_ascii=False, indent=2),
            "reproducibility_manifest.json",
            "application/json",
        )

    st.divider()
    st.markdown("#### 可重現性即時驗證 (Determinism / Reproducibility Check)")
    st.write(
        "按下下方按鈕，系統會在相同資料快照與參數下**從頭重新執行一次**完整 Black-Litterman 滾動回測引擎，"
        "並逐位元比對 `result_hash`（由淨值曲線與逐筆交易紀錄共同產生的 SHA-256 指紋）。"
    )
    if st.button("🧪 一鍵驗證可重現性 (Re-run & Verify SHA-256)"):
        verify_res = run_full_pipeline(prices, data_info, profile, active_cfg)
        h1, h2 = m["result_hash"], verify_res["manifest"]["result_hash"]
        if h1 == h2 and m["trades_hash"] == verify_res["manifest"]["trades_hash"]:
            st.success(f"✅ 驗證通過！兩次獨立執行的 SHA-256 指紋完全一致：`result_hash = {h2}` ｜ `trades_hash = {verify_res['manifest']['trades_hash']}`")
        else:
            st.error(f"❌ 驗證失敗：{h1} vs {h2}")

    with st.expander("展開完整 Reproducibility Manifest JSON"):
        st.json(m)
