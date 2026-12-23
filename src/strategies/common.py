"""策略共用工具：绩效指标、月末判定、次月首日收盘成交回测引擎。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def calc_perf_metrics(nav: pd.Series, trading_days_per_year: int = 252) -> dict:
    """根据日频净值序列计算累计收益、年化收益、年化波动、最大回撤、夏普(rf=0)、卡玛、月胜率。"""
    s = nav.dropna().astype(float)
    if len(s) < 2:
        return {}
    s = s / s.iloc[0]
    total_ret = float(s.iloc[-1] - 1.0)
    n_days = len(s) - 1
    cagr = float(s.iloc[-1] ** (trading_days_per_year / n_days) - 1.0) if n_days > 0 else 0.0
    rets = s.pct_change().dropna()
    ann_vol = float(rets.std(ddof=1) * np.sqrt(trading_days_per_year)) if len(rets) > 1 else 0.0
    running_max = s.cummax()
    dd = s / running_max - 1.0
    max_dd = float(dd.min())
    sharpe = float(cagr / ann_vol) if ann_vol > 0 else 0.0
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    # 月胜率
    m_nav = s.resample("ME").last().dropna()
    m_ret = m_nav.pct_change().dropna()
    win_rate = float((m_ret > 0).mean()) if len(m_ret) > 0 else 0.0

    return {
        "start_date": s.index[0].strftime("%Y-%m-%d"),
        "end_date": s.index[-1].strftime("%Y-%m-%d"),
        "days": len(s),
        "total_ret": round(total_ret, 4),
        "cagr": round(cagr, 4),
        "ann_vol": round(ann_vol, 4),
        "max_dd": round(max_dd, 4),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "monthly_win_rate": round(win_rate, 4),
    }


def month_end_mask(index: pd.DatetimeIndex) -> pd.Series:
    """给定交易日序列，标记每个自然月的最后一个交易日。"""
    s = pd.Series(index.to_period("M"), index=index)
    return s != s.shift(-1)


def run_monthly_backtest(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    cash_annual_yield: float = 0.0,
    fee_rate: float = 0.0,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    严格按「月末收盘算信号 -> 下月首个交易日收盘成交（当日旧仓计收益，次日起新仓计收益）」回测。

    Args:
        prices: 日频收盘价 DataFrame，列为资产名（不含 cash）。
        signals: 以信号日（月末交易日）为 index 的目标权重 DataFrame，列为 prices.columns + ["cash"]（若无 cash 自动补 1-sum）。
        cash_annual_yield: 现金年化收益率（如 0.023 表示 2.30%）。
        fee_rate: 单边交易费率（如 0.0005 表示万 5）。
    """
    px = prices.sort_index().copy()
    if end_date:
        px = px.loc[:end_date]
    rets = px.pct_change().fillna(0.0)
    daily_cash = (1.0 + cash_annual_yield) ** (1.0 / 252.0) - 1.0 if cash_annual_yield > 0 else 0.0
    assets = list(px.columns)

    sig = signals.copy().sort_index()
    if "cash" not in sig.columns:
        sig["cash"] = 1.0 - sig[assets].sum(axis=1)

    dates = px.index
    # 把信号日映射到“次月首个交易日”执行
    pos_map = {d: i for i, d in enumerate(dates)}
    exec_targets: dict[pd.Timestamp, np.ndarray] = {}
    for sig_dt, row in sig.iterrows():
        if sig_dt in pos_map:
            i = pos_map[sig_dt]
            if i + 1 < len(dates):
                exec_dt = dates[i + 1]
                w = np.array([float(row[a]) for a in assets] + [float(row["cash"])], dtype=float)
                exec_targets[exec_dt] = w

    if start_date:
        start_ts = pd.Timestamp(start_date)
        # 找起始日及之前的最近一次已生效权重作为初始仓位
        init_w = np.zeros(len(assets) + 1, dtype=float)
        init_w[-1] = 1.0
        for edt in sorted(exec_targets.keys()):
            if edt <= start_ts:
                init_w = exec_targets[edt]
        sim_dates = dates[dates >= start_ts]
    else:
        init_w = np.zeros(len(assets) + 1, dtype=float)
        init_w[-1] = 1.0
        sim_dates = dates

    nav_vals = np.empty(len(sim_dates), dtype=float)
    nav = 1.0
    cur_w = init_w.copy()
    records = []

    for idx, dt in enumerate(sim_dates):
        if idx == 0:
            nav_vals[idx] = nav
            # 如果回测首日恰好是调仓日，记录目标权重（无旧仓漂移）
            if dt in exec_targets:
                cur_w = exec_targets[dt].copy()
                records.append({"exec_date": dt.strftime("%Y-%m-%d"), **{a: cur_w[j] for j, a in enumerate(assets)}, "cash": cur_w[-1], "turnover": 0.0})
            continue

        # 当日收益由旧仓位承担
        r_vec = np.array([float(rets.loc[dt, a]) for a in assets] + [daily_cash], dtype=float)
        port_ret = float(np.dot(cur_w, r_vec))
        nav *= 1.0 + port_ret
        # 权重自然漂移
        grown = cur_w * (1.0 + r_vec)
        s_grown = float(grown.sum())
        if s_grown > 0:
            cur_w = grown / s_grown

        # 收盘调仓
        if dt in exec_targets:
            tgt_w = exec_targets[dt]
            # 仅对风险资产计算买卖单边换手（现金端不收交易费）
            turnover = float(np.abs(tgt_w[:-1] - cur_w[:-1]).sum())
            if fee_rate > 0 and turnover > 0:
                nav *= 1.0 - fee_rate * turnover
            cur_w = tgt_w.copy()
            records.append(
                {
                    "exec_date": dt.strftime("%Y-%m-%d"),
                    **{a: round(float(cur_w[j]), 6) for j, a in enumerate(assets)},
                    "cash": round(float(cur_w[-1]), 6),
                    "turnover": round(turnover, 6),
                }
            )

        nav_vals[idx] = nav

    nav_series = pd.Series(nav_vals, index=sim_dates, name="nav")
    trades_df = pd.DataFrame(records)
    return nav_series, trades_df
