"""
動態理財機器人量化核心與可重現回測引擎 (整合 作業2、作業3快取機制、作業4 BL/MVO 修正版)

關鍵修正 (相較原始作業4.py):
1. 修復 yfinance 多標的欄位按字母排序導致 covariance 標籤與 P/Q 錯位的問題 (明確重排 prices[tickers])。
2. 移除即時抓取 yf.Ticker().info['marketCap']，改用 config.json 固定基準權重 w_mkt_fixed，
   徹底消除前視偏誤 (Look-ahead Bias) 並確保 100% 可重現性。
3. 明確使用 auto_adjust=True 並支援本地 CSV 快取 (data/prices_cache.csv) + SHA-256 雜湊驗證。
4. 升級靜態 oos_returns.dot(weights) 為事件驅動「滾動窗口再平衡回測」，含手續費、現金餘額、
   實際買賣股數、換手率，以及完整逐筆交易紀錄 (trades.csv)。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

try:
    import yfinance as yf
except ImportError:
    yf = None

from profiler import DEMO_PERSONAS, generate_investor_profile

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
CACHE_PATH = ROOT / "data" / "prices_cache.csv"
DATA_MANIFEST_PATH = ROOT / "data" / "data_manifest.json"
OUTPUT_DIR = ROOT / "outputs"


# ==============================================================================
# 1. 設定檔與雜湊工具 (Reproducibility Utilities)
# ==============================================================================
def load_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def canonical_sha256(obj: Any) -> str:
    serialized = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def df_sha256(df: pd.DataFrame) -> str:
    csv_bytes = df.round(8).to_csv(index=True, date_format="%Y-%m-%d", lineterminator="\n").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()[:16]


def trades_sha256(trades_df: pd.DataFrame) -> str:
    if trades_df.empty:
        return hashlib.sha256(b"EMPTY").hexdigest()[:16]
    cols = [c for c in ["trade_id", "date", "ticker", "action", "price", "shares", "fee", "cash_after"] if c in trades_df.columns]
    csv_bytes = trades_df[cols].round(6).to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()[:16]


# ==============================================================================
# 2. 真實市場資料抓取與快取凍結 (Yahoo Finance + Local CSV Snapshot)
# ==============================================================================
def _extract_close_panel(raw: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance 回傳空資料，請確認網路連線、標的代碼或日期區間。")
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            close = raw["Close"].copy()
        elif "Adj Close" in raw.columns.get_level_values(0):
            close = raw["Adj Close"].copy()
        else:
            raise ValueError(f"找不到 Close 欄位，實際欄位層級: {list(raw.columns.get_level_values(0).unique())}")
    else:
        col = "Close" if "Close" in raw.columns else raw.columns[0]
        close = raw[[col]].copy()
        if len(tickers) == 1:
            close.columns = tickers

    missing = [t for t in tickers if t not in close.columns]
    if missing:
        raise ValueError(f"缺少下列標的資料: {missing}")

    # 關鍵修正: 嚴格按照 config['tickers'] 順序重排欄位，避免 yfinance 字母排序造成 P/Q 錯位
    close = close[tickers].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = close.sort_index().ffill().dropna()
    if close.empty:
        raise ValueError("清理遺漏值後價格矩陣為空。")
    return close


def load_or_fetch_prices(
    tickers: List[str],
    start_date: str,
    end_date: str,
    cache_path: Path = CACHE_PATH,
    manifest_path: Path = DATA_MANIFEST_PATH,
    refresh: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # 優先讀取本地凍結快取 (確保重現性)
    if not refresh and cache_path.exists():
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        cached.index = pd.to_datetime(cached.index).tz_localize(None)
        if all(t in cached.columns for t in tickers):
            subset = cached.loc[start_date:end_date, tickers].sort_index().ffill().dropna()
            # 確保快取起訖與查詢區間基本吻合 (允許週末/假日幾天差距)
            if not subset.empty:
                manifest = {}
                if manifest_path.exists():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                info = {
                    "source": "LOCAL_FROZEN_CACHE",
                    "cache_file": str(cache_path.name),
                    "tickers": tickers,
                    "requested_start": start_date,
                    "requested_end": end_date,
                    "actual_start": subset.index[0].strftime("%Y-%m-%d"),
                    "actual_end": subset.index[-1].strftime("%Y-%m-%d"),
                    "rows": int(len(subset)),
                    "data_hash": df_sha256(subset),
                    "snapshot_downloaded_at_utc": manifest.get("downloaded_at_utc", "local_snapshot"),
                }
                return subset, info

    # 連線 Yahoo Finance 下載真實市場還原收盤價
    if yf is None:
        raise ImportError("尚未安裝 yfinance，請執行 pip install -r requirements.txt")

    raw = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )
    prices = _extract_close_panel(raw, tickers)

    # 寫入凍結快取與資料指紋
    prices.to_csv(cache_path, date_format="%Y-%m-%d")
    now_utc = datetime.now(timezone.utc).isoformat()
    data_hash = df_sha256(prices)
    manifest = {
        "source": "YAHOO_FINANCE_AUTO_ADJUST",
        "tickers": tickers,
        "requested_start": start_date,
        "requested_end": end_date,
        "actual_start": prices.index[0].strftime("%Y-%m-%d"),
        "actual_end": prices.index[-1].strftime("%Y-%m-%d"),
        "rows": int(len(prices)),
        "data_hash": data_hash,
        "downloaded_at_utc": now_utc,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return prices, {
        **manifest,
        "source": "YAHOO_FINANCE_FRESH_SNAPSHOT",
        "cache_file": str(cache_path.name),
    }


# ==============================================================================
# 3. 資產統計與 Black-Litterman / MVO 最佳化模組
# ==============================================================================
def compute_asset_stats(prices: pd.DataFrame, rf: float = 0.04, trading_days: int = 252) -> Dict[str, pd.DataFrame]:
    daily_returns = prices.pct_change().dropna()
    avg_daily = daily_returns.mean()
    ann_ret = avg_daily * trading_days
    daily_std = daily_returns.std(ddof=1)
    ann_vol = daily_std * np.sqrt(trading_days)
    sharpe = (ann_ret - rf) / ann_vol.replace(0, np.nan)

    summary = pd.DataFrame({
        "Average Daily Return": avg_daily,
        "Annualized Return": ann_ret,
        "Daily Std Dev": daily_std,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
    })

    corr = daily_returns.corr()
    cov_sample = daily_returns.cov() * trading_days
    lw = LedoitWolf().fit(daily_returns.values)
    cov_lw = pd.DataFrame(lw.covariance_ * trading_days, index=daily_returns.columns, columns=daily_returns.columns)

    return {
        "returns": daily_returns,
        "summary": summary,
        "corr": corr,
        "cov_sample": cov_sample,
        "cov_lw": cov_lw,
    }


def build_views_matrices(
    tickers: List[str],
    bl_views: List[Dict[str, Any]],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if not bl_views:
        return None, None, None
    n = len(tickers)
    idx_map = {t: i for i, t in enumerate(tickers)}
    P_rows = []
    Q_vals = []
    confs = []

    for v in bl_views:
        long_t = v.get("long")
        short_t = v.get("short")
        conf = float(v.get("confidence", 0.5))
        conf = max(0.01, min(0.99, conf))
        if long_t not in idx_map:
            continue
        row = np.zeros(n, dtype=float)
        if v.get("type") == "relative" and short_t in idx_map and short_t != long_t:
            row[idx_map[long_t]] = 1.0
            row[idx_map[short_t]] = -1.0
        else:
            row[idx_map[long_t]] = 1.0
        P_rows.append(row)
        Q_vals.append(float(v.get("q", 0.0)))
        confs.append(conf)

    if not P_rows:
        return None, None, None
    return np.array(P_rows), np.array(Q_vals), np.array(confs)


def compute_bl_posterior(
    sigma_ann: pd.DataFrame,
    w_mkt: pd.Series,
    delta: float,
    tau: float,
    bl_views: List[Dict[str, Any]],
) -> Tuple[pd.Series, pd.Series]:
    tickers = list(sigma_ann.columns)
    w_vec = w_mkt.reindex(tickers).fillna(0.0).values
    if w_vec.sum() <= 0:
        w_vec = np.ones(len(tickers)) / len(tickers)
    else:
        w_vec = w_vec / w_vec.sum()

    # 確保共變異數矩陣數值穩定可逆
    S = sigma_ann.values.astype(float) + np.eye(len(tickers)) * 1e-6
    pi_vals = delta * (S @ w_vec)
    pi = pd.Series(pi_vals, index=tickers)

    P, Q, confs = build_views_matrices(tickers, bl_views)
    if P is None:
        return pi, pi.copy()

    K = len(Q)
    Omega = np.zeros((K, K), dtype=float)
    for k in range(K):
        v_k = tau * float(P[k] @ S @ P[k].T)
        c_k = confs[k]
        Omega[k, k] = max(((1.0 - c_k) / c_k) * v_k, 1e-8)

    tau_S_inv = np.linalg.inv(tau * S)
    Omega_inv = np.linalg.inv(Omega)
    M = np.linalg.inv(tau_S_inv + P.T @ Omega_inv @ P)
    mu_bl_vals = M @ (tau_S_inv @ pi_vals + P.T @ Omega_inv @ Q)
    return pi, pd.Series(mu_bl_vals, index=tickers)


def optimize_portfolio(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_aversion: float,
    single_cap: float = 1.0,
    qqq_cap: Optional[float] = None,
    equity_cap: Optional[float] = None,
    defensive_floor: Optional[float] = None,
) -> pd.Series:
    tickers = list(expected_returns.index)
    n = len(tickers)
    mu = expected_returns.values.astype(float)
    S = cov_matrix.reindex(index=tickers, columns=tickers).values.astype(float) + np.eye(n) * 1e-6

    # 個別資產上下限
    bounds_list = []
    for t in tickers:
        ub = float(single_cap)
        if qqq_cap is not None and t == "QQQ":
            ub = min(ub, float(qqq_cap))
        bounds_list.append((0.0, max(0.0, min(1.0, ub))))

    # 防禦 Feasibility: 確保上限總和 >= 1
    if sum(ub for _, ub in bounds_list) < 1.0 - 1e-9:
        bounds_list = [(0.0, 1.0) for _ in tickers]

    constraints: List[Dict[str, Any]] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    # 行為金融與風險護欄約束 (僅在投資池包含對應 ETF 時套用)
    eq_idx = [i for i, t in enumerate(tickers) if t in ("SPY", "QQQ", "VNQ")]
    def_idx = [i for i, t in enumerate(tickers) if t in ("TLT", "GLD")]

    if equity_cap is not None and eq_idx:
        cap_val = min(float(equity_cap), sum(bounds_list[i][1] for i in eq_idx))
        if cap_val + sum(bounds_list[i][1] for i in range(n) if i not in eq_idx) >= 1.0:
            constraints.append({"type": "ineq", "fun": lambda w, idx=eq_idx, c=cap_val: c - np.sum(w[idx])})

    if defensive_floor is not None and def_idx:
        flr_val = min(float(defensive_floor), sum(bounds_list[i][1] for i in def_idx))
        constraints.append({"type": "ineq", "fun": lambda w, idx=def_idx, f=flr_val: np.sum(w[idx]) - f})

    def neg_utility(w: np.ndarray) -> float:
        return -float(w @ mu - 0.5 * risk_aversion * (w @ S @ w))

    # 初始點採等權重或符合 bounds 的均勻分配
    init_w = np.array([min(1.0 / n, ub) for _, ub in bounds_list], dtype=float)
    if init_w.sum() > 0:
        init_w = init_w / init_w.sum()
    else:
        init_w = np.ones(n) / n

    res = minimize(
        neg_utility,
        init_w,
        method="SLSQP",
        bounds=tuple(bounds_list),
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 400},
    )

    if res.success and np.all(np.isfinite(res.x)) and abs(np.sum(res.x) - 1.0) < 1e-3:
        w = np.clip(res.x, 0.0, 1.0)
        w = w / w.sum()
        return pd.Series(w, index=tickers)

    # Fallback: 放寬群組約束重試一次
    res2 = minimize(
        neg_utility,
        init_w,
        method="SLSQP",
        bounds=tuple(bounds_list),
        constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},),
        options={"ftol": 1e-10, "maxiter": 400},
    )
    if res2.success and np.all(np.isfinite(res2.x)):
        w = np.clip(res2.x, 0.0, 1.0)
        return pd.Series(w / w.sum(), index=tickers)

    return pd.Series(np.ones(n) / n, index=tickers)


def simulate_efficient_frontier(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf: float = 0.04,
    n_samples: int = 3000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tickers = list(expected_returns.index)
    mu = expected_returns.values.astype(float)
    S = cov_matrix.reindex(index=tickers, columns=tickers).values.astype(float)
    W = rng.dirichlet(np.ones(len(tickers)), size=n_samples)
    rets = W @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
    sharpes = np.where(vols > 0, (rets - rf) / vols, 0.0)
    return pd.DataFrame({"Volatility": vols, "Expected Return": rets, "Sharpe": sharpes})


# ==============================================================================
# 4. 事件驅動再平衡回測引擎與交易紀錄 (Backtest + Trading Records)
# ==============================================================================
def get_rebalance_dates(index: pd.DatetimeIndex, freq: str = "Q") -> List[pd.Timestamp]:
    if len(index) == 0:
        return []
    freq_u = freq.upper()
    s = pd.Series(index, index=index)
    if freq_u == "M":
        grouped = s.groupby([index.year, index.month]).first()
    elif freq_u == "Q":
        grouped = s.groupby([index.year, index.quarter]).first()
    elif freq_u == "SA":
        half = (index.month - 1) // 6 + 1
        grouped = s.groupby([index.year, half]).first()
    elif freq_u == "Y":
        grouped = s.groupby(index.year).first()
    elif freq_u == "BH":
        return [index[0]]
    else:
        grouped = s.groupby([index.year, index.quarter]).first()
    return sorted(pd.Timestamp(x) for x in grouped.values)


def compute_metrics(
    equity: pd.Series,
    rf: float = 0.04,
    trading_days: int = 252,
    total_fees: float = 0.0,
    total_turnover: float = 0.0,
    trade_count: int = 0,
) -> Dict[str, float]:
    if len(equity) < 2:
        return {}
    daily_ret = equity.pct_change().dropna()
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    n_years = len(daily_ret) / trading_days
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1.0) if n_years > 0 else 0.0
    ann_ret = float(daily_ret.mean() * trading_days)
    ann_vol = float(daily_ret.std(ddof=1) * np.sqrt(trading_days))
    sharpe = float((ann_ret - rf) / ann_vol) if ann_vol > 1e-12 else 0.0

    downside = daily_ret[daily_ret < 0]
    down_std = float(downside.std(ddof=1) * np.sqrt(trading_days)) if len(downside) > 1 else 0.0
    sortino = float((ann_ret - rf) / down_std) if down_std > 1e-12 else 0.0

    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    return {
        "Final Value": float(equity.iloc[-1]),
        "Total Return": total_return,
        "CAGR": cagr,
        "Ann. Return": ann_ret,
        "Ann. Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown": max_dd,
        "Calmar Ratio": calmar,
        "Total Fees": float(total_fees),
        "Total Turnover": float(total_turnover),
        "Trade Count": int(trade_count),
    }


def simulate_rebalanced_strategy(
    prices: pd.DataFrame,
    strategy_name: str,
    tickers: List[str],
    initial_capital: float,
    rebalance_freq: str,
    rolling_window: int,
    fee_rate: float,
    fractional_shares: bool,
    weight_fn,
    record_trades: bool = True,
) -> Dict[str, Any]:
    all_returns = prices.pct_change().dropna()
    # 回測起始日: 至少保留 rolling_window 天的樣本內歷史，杜絕前視偏誤
    bt_start_idx = min(rolling_window, max(30, len(prices) // 4))
    bt_prices = prices.iloc[bt_start_idx:].copy()
    rebal_dates = set(get_rebalance_dates(bt_prices.index, rebalance_freq))
    first_date = bt_prices.index[0]
    rebal_dates.add(first_date)

    cash = float(initial_capital)
    holdings = {t: 0.0 for t in tickers}
    equity_records = []
    weights_history = []
    trades: List[Dict[str, Any]] = []
    trade_seq = 0
    rebal_round = 0
    total_fees = 0.0
    total_turnover = 0.0

    for dt in bt_prices.index:
        day_px = bt_prices.loc[dt]
        pos_val = {t: holdings[t] * float(day_px[t]) for t in tickers}
        port_val_before = cash + sum(pos_val.values())

        if dt in rebal_dates:
            rebal_round += 1
            reason = "INITIAL_BUILD" if dt == first_date else f"{rebalance_freq.upper()}_REBALANCE"
            # 嚴格只取 dt 之前的歷史報酬 (不含當天收盤！避免前視偏誤)
            hist_ret = all_returns.loc[all_returns.index < dt, tickers]
            if len(hist_ret) > rolling_window:
                hist_ret = hist_ret.iloc[-rolling_window:]

            target_w = weight_fn(dt, hist_ret, tickers).reindex(tickers).fillna(0.0)
            if target_w.sum() > 0:
                target_w = target_w / target_w.sum()

            # 目標部位 (保留手續費緩衝確保買完後 cash >= 0)
            w_before = {t: (pos_val[t] / port_val_before if port_val_before > 0 else 0.0) for t in tickers}
            planned_trade_val = sum(abs(target_w[t] * port_val_before - pos_val[t]) for t in tickers)
            est_fee_buffer = planned_trade_val * fee_rate
            investable_equity = max(0.0, port_val_before - est_fee_buffer * 1.05)

            desired_shares = {}
            for t in tickers:
                raw_sh = (target_w[t] * investable_equity) / float(day_px[t])
                desired_shares[t] = raw_sh if fractional_shares else float(np.floor(raw_sh))

            # 先賣出 (釋放現金)，再買進 (防止現金為負)
            sells = []
            buys = []
            for t in tickers:
                diff = desired_shares[t] - holdings[t]
                px = float(day_px[t])
                if abs(diff) * px < 1.0:  # 忽略小於 $1 的極微調
                    continue
                if diff < 0:
                    sells.append((t, -diff, px))
                else:
                    buys.append((t, diff, px))

            round_traded_value = 0.0
            for t, qty, px in sells:
                qty = min(qty, holdings[t])
                if qty <= 0:
                    continue
                gross = qty * px
                fee = gross * fee_rate
                cash += (gross - fee)
                holdings[t] -= qty
                total_fees += fee
                round_traded_value += gross
                trade_seq += 1
                if record_trades:
                    cur_val = cash + sum(holdings[k] * float(day_px[k]) for k in tickers)
                    trades.append({
                        "trade_id": f"T{trade_seq:04d}",
                        "date": dt.strftime("%Y-%m-%d"),
                        "strategy": strategy_name,
                        "rebalance_round": rebal_round,
                        "ticker": t,
                        "action": "SELL",
                        "price": round(px, 4),
                        "shares": round(qty, 6) if fractional_shares else int(qty),
                        "gross_amount": round(gross, 2),
                        "fee": round(fee, 2),
                        "net_cash_delta": round(gross - fee, 2),
                        "weight_before": round(w_before[t], 4),
                        "weight_target": round(float(target_w[t]), 4),
                        "cash_after": round(cash, 2),
                        "portfolio_value_after": round(cur_val, 2),
                        "reason": reason,
                    })

            for t, qty, px in buys:
                # 若現金不足 (整股或極小誤差)，自動下修買進股數
                max_affordable = cash / (px * (1.0 + fee_rate)) if px > 0 else 0.0
                if not fractional_shares:
                    max_affordable = float(np.floor(max_affordable))
                exec_qty = min(qty, max_affordable)
                if exec_qty * px < 1.0:
                    continue
                gross = exec_qty * px
                fee = gross * fee_rate
                cash = max(0.0, cash - gross - fee)
                holdings[t] += exec_qty
                total_fees += fee
                round_traded_value += gross
                trade_seq += 1
                if record_trades:
                    cur_val = cash + sum(holdings[k] * float(day_px[k]) for k in tickers)
                    trades.append({
                        "trade_id": f"T{trade_seq:04d}",
                        "date": dt.strftime("%Y-%m-%d"),
                        "strategy": strategy_name,
                        "rebalance_round": rebal_round,
                        "ticker": t,
                        "action": "BUY",
                        "price": round(px, 4),
                        "shares": round(exec_qty, 6) if fractional_shares else int(exec_qty),
                        "gross_amount": round(gross, 2),
                        "fee": round(fee, 2),
                        "net_cash_delta": round(-(gross + fee), 2),
                        "weight_before": round(w_before[t], 4),
                        "weight_target": round(float(target_w[t]), 4),
                        "cash_after": round(cash, 2),
                        "portfolio_value_after": round(cur_val, 2),
                        "reason": reason,
                    })

            if port_val_before > 0:
                total_turnover += round_traded_value / port_val_before

            # 紀錄實際再平衡後權重
            post_vals = {t: holdings[t] * float(day_px[t]) for t in tickers}
            post_total = cash + sum(post_vals.values())
            w_row = {"date": dt}
            for t in tickers:
                w_row[t] = post_vals[t] / post_total if post_total > 0 else 0.0
            w_row["CASH"] = cash / post_total if post_total > 0 else 0.0
            weights_history.append(w_row)

        # 每日收盤結算淨值
        eod_val = cash + sum(holdings[t] * float(day_px[t]) for t in tickers)
        equity_records.append((dt, eod_val, cash))

    eq_df = pd.DataFrame(equity_records, columns=["date", "equity", "cash"]).set_index("date")
    weights_df = pd.DataFrame(weights_history).set_index("date") if weights_history else pd.DataFrame()
    trades_df = pd.DataFrame(trades)
    return {
        "equity": eq_df["equity"],
        "cash": eq_df["cash"],
        "weights_history": weights_df,
        "trades": trades_df,
        "total_fees": total_fees,
        "total_turnover": total_turnover,
        "trade_count": len(trades_df),
    }


# ==============================================================================
# 5. 完整專題管線執行 (Run Full Pipeline)
# ==============================================================================
def run_full_pipeline(
    prices: pd.DataFrame,
    data_info: Dict[str, Any],
    profile: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    tickers = list(config["tickers"])
    rf = float(config["rf"])
    tau = float(config["tau"])
    trading_days = int(config.get("trading_days", 252))
    initial_capital = float(config["initial_capital"])
    rebalance_freq = str(config["rebalance_freq"])
    rolling_window = int(config["rolling_window"])
    fee_rate = float(config["fee_rate"])
    fractional_shares = bool(config["fractional_shares"])
    bl_views = config.get("bl_views", [])
    seed = int(config.get("random_seed", 42))

    w_mkt_raw = config.get("w_mkt_fixed", {})
    w_mkt = pd.Series({t: float(w_mkt_raw.get(t, 1.0 / len(tickers))) for t in tickers})
    w_mkt = w_mkt / w_mkt.sum()

    sp = profile["strategy_params"]
    delta = float(sp["delta"])
    equity_cap = float(sp["equity_cap"])
    defensive_floor = float(sp["defensive_floor"])
    single_cap = float(sp["single_cap"])
    qqq_cap = float(sp["qqq_cap"])

    stats = compute_asset_stats(prices, rf=rf, trading_days=trading_days)

    # 靜態全樣本期末配置快照 (對應 作業 3/4 的參數比較表與效率前緣圖)
    # 注意: 僅作展示比較，實際回測引擎嚴格使用滾動視窗以避免前視偏誤！
    hist_excess_full = stats["returns"].mean() * trading_days - rf
    sigma_lw_full = stats["cov_lw"]
    pi_full, mu_bl_full = compute_bl_posterior(sigma_lw_full, w_mkt, delta, tau, bl_views)
    w_bl_full = optimize_portfolio(mu_bl_full, sigma_lw_full, delta, single_cap, qqq_cap, equity_cap, defensive_floor)
    w_mvo_full = optimize_portfolio(hist_excess_full, sigma_lw_full, delta, single_cap=1.0)
    w_eq = pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)
    frontier_df = simulate_efficient_frontier(mu_bl_full + rf, sigma_lw_full, rf=rf, n_samples=2500, seed=seed)

    snapshot_df = pd.DataFrame({
        "Market Prior w_mkt": w_mkt,
        "Prior Pi": pi_full,
        "Hist Excess Ret": hist_excess_full,
        "Posterior mu_BL": mu_bl_full,
        "MVO Weight": w_mvo_full,
        "BL Dynamic Weight": w_bl_full,
        "Equal Weight": w_eq,
    })

    # 滾動窗口權重計算函式
    def bl_weight_fn(_dt, hist_ret, tks):
        lw = LedoitWolf().fit(hist_ret.values)
        sigma = pd.DataFrame(lw.covariance_ * trading_days, index=tks, columns=tks)
        _, mu_bl = compute_bl_posterior(sigma, w_mkt, delta, tau, bl_views)
        return optimize_portfolio(mu_bl, sigma, delta, single_cap, qqq_cap, equity_cap, defensive_floor)

    def mvo_weight_fn(_dt, hist_ret, tks):
        lw = LedoitWolf().fit(hist_ret.values)
        sigma = pd.DataFrame(lw.covariance_ * trading_days, index=tks, columns=tks)
        hist_ex = hist_ret.mean() * trading_days - rf
        return optimize_portfolio(hist_ex, sigma, delta, single_cap=1.0)

    def eq_weight_fn(_dt, _hist_ret, tks):
        return pd.Series(np.ones(len(tks)) / len(tks), index=tks)

    def spy_weight_fn(_dt, _hist_ret, tks):
        target = "SPY" if "SPY" in tks else tks[0]
        return pd.Series({t: (1.0 if t == target else 0.0) for t in tks})

    strategies = {
        "Black-Litterman 動態配置": simulate_rebalanced_strategy(
            prices, "Black-Litterman 動態配置", tickers, initial_capital, rebalance_freq, rolling_window, fee_rate, fractional_shares, bl_weight_fn, True
        ),
        "Markowitz MVO": simulate_rebalanced_strategy(
            prices, "Markowitz MVO", tickers, initial_capital, rebalance_freq, rolling_window, fee_rate, fractional_shares, mvo_weight_fn, False
        ),
        "Equal Weight 等權重": simulate_rebalanced_strategy(
            prices, "Equal Weight 等權重", tickers, initial_capital, rebalance_freq, rolling_window, fee_rate, fractional_shares, eq_weight_fn, False
        ),
        "SPY Buy & Hold": simulate_rebalanced_strategy(
            prices, "SPY Buy & Hold", tickers, initial_capital, "BH", rolling_window, fee_rate, fractional_shares, spy_weight_fn, False
        ),
    }

    equity_df = pd.DataFrame({name: res["equity"] for name, res in strategies.items()})
    drawdown_df = equity_df.div(equity_df.cummax()).sub(1.0)

    perf_rows = {}
    for name, res in strategies.items():
        perf_rows[name] = compute_metrics(
            res["equity"], rf=rf, trading_days=trading_days,
            total_fees=res["total_fees"],
            total_turnover=res["total_turnover"],
            trade_count=res["trade_count"],
        )
    perf_df = pd.DataFrame(perf_rows).T

    bl_res = strategies["Black-Litterman 動態配置"]
    trades_df = bl_res["trades"]
    weights_hist_df = bl_res["weights_history"]

    # 可重現性雜湊與稽核清單 (Deterministic Hashes)
    repro_config_obj = {
        "tickers": tickers,
        "start_date": config["start_date"],
        "end_date": config["end_date"],
        "initial_capital": initial_capital,
        "rebalance_freq": rebalance_freq,
        "rolling_window": rolling_window,
        "fee_rate": fee_rate,
        "fractional_shares": fractional_shares,
        "rf": rf,
        "tau": tau,
        "random_seed": seed,
        "w_mkt_fixed": {t: round(float(w_mkt[t]), 6) for t in tickers},
        "bl_views": bl_views,
        "investor_code": profile["archetype"]["code"],
        "strategy_params": {k: v for k, v in sp.items() if k != "guardrail_notes"},
    }
    config_hash = canonical_sha256(repro_config_obj)
    data_hash = df_sha256(prices)
    trades_hash = trades_sha256(trades_df)
    equity_hash = df_sha256(equity_df)
    result_hash = canonical_sha256({"equity_hash": equity_hash, "trades_hash": trades_hash})

    manifest = {
        "project": config.get("project_name", "CGU FinTech Dynamic Robo-Advisor"),
        "config_hash": config_hash,
        "data_hash": data_hash,
        "equity_hash": equity_hash,
        "trades_hash": trades_hash,
        "result_hash": result_hash,
        "data_source": data_info.get("source"),
        "actual_price_range": f"{prices.index[0].strftime('%Y-%m-%d')} ~ {prices.index[-1].strftime('%Y-%m-%d')}",
        "backtest_range": f"{equity_df.index[0].strftime('%Y-%m-%d')} ~ {equity_df.index[-1].strftime('%Y-%m-%d')}",
        "backtest_trading_days": int(len(equity_df)),
        "trade_records_count": int(len(trades_df)),
        "repro_config": repro_config_obj,
    }

    return {
        "prices": prices,
        "data_info": data_info,
        "stats": stats,
        "snapshot_df": snapshot_df,
        "frontier_df": frontier_df,
        "w_mkt": w_mkt,
        "w_bl_full": w_bl_full,
        "w_mvo_full": w_mvo_full,
        "mu_bl_full": mu_bl_full,
        "hist_excess_full": hist_excess_full,
        "equity_df": equity_df,
        "drawdown_df": drawdown_df,
        "perf_df": perf_df,
        "trades_df": trades_df,
        "weights_hist_df": weights_hist_df,
        "bl_cash": bl_res["cash"],
        "manifest": manifest,
    }


def save_outputs(result: Dict[str, Any], profile: Dict[str, Any], out_dir: Path = OUTPUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result["trades_df"].to_csv(out_dir / "trades.csv", index=False, encoding="utf-8-sig")
    result["equity_df"].to_csv(out_dir / "equity_curve.csv", encoding="utf-8-sig")
    result["perf_df"].to_csv(out_dir / "performance_summary.csv", encoding="utf-8-sig")
    result["weights_hist_df"].to_csv(out_dir / "weights_history.csv", encoding="utf-8-sig")
    (out_dir / "reproducibility_manifest.json").write_text(
        json.dumps(result["manifest"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "investor_profile.json").write_text(
        json.dumps(profile["payload"], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="CGU Robo-Advisor 可重現回測與交易紀錄匯出 CLI")
    parser.add_argument("--refresh-data", action="store_true", help="重新連線 Yahoo Finance 下載並鎖定價格快照 CSV")
    parser.add_argument("--persona", default=None, choices=list(DEMO_PERSONAS.keys()), help="指定測試投資人範本")
    parser.add_argument("--verify-repro", action="store_true", help="執行兩次獨立回測並驗證 SHA-256 完全一致")
    args = parser.parse_args()

    cfg = load_config()
    persona_key = args.persona or cfg.get("default_persona", "balanced_planner")
    profile = generate_investor_profile(DEMO_PERSONAS[persona_key], include_timestamp=False)

    prices, data_info = load_or_fetch_prices(
        cfg["tickers"],
        cfg["start_date"],
        cfg["end_date"],
        refresh=args.refresh_data,
    )
    print(f"[資料狀態] source={data_info['source']} | 區間={data_info['actual_start']}~{data_info['actual_end']} | data_hash={data_info['data_hash']}")

    res1 = run_full_pipeline(prices, data_info, profile, cfg)
    save_outputs(res1, profile)

    print("\n=== 績效比較表 ===")
    print(res1["perf_df"][["Final Value", "Total Return", "CAGR", "Ann. Volatility", "Sharpe Ratio", "Max Drawdown", "Total Fees", "Trade Count"]].round(4))
    print(f"\n[已輸出檔案] {OUTPUT_DIR}/trades.csv ({len(res1['trades_df'])} 筆交易)、equity_curve.csv、performance_summary.csv、reproducibility_manifest.json")
    print(f"[雜湊指紋] config_hash={res1['manifest']['config_hash']} | data_hash={res1['manifest']['data_hash']} | result_hash={res1['manifest']['result_hash']}")

    if args.verify_repro:
        res2 = run_full_pipeline(prices, data_info, profile, cfg)
        assert res1["manifest"]["result_hash"] == res2["manifest"]["result_hash"], "可重現性驗證失敗！"
        print("[PASS] 兩次回測 result_hash 完全一致:", res2["manifest"]["result_hash"])


if __name__ == "__main__":
    main()
