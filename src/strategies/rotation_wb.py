"""策略 1：创/红 (WB) 经典 250 日动量 + 20 日波动率目标 18% 轮动策略。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import calc_perf_metrics, month_end_mask, run_monthly_backtest


def generate_signals(
    cyb_close: pd.Series,
    div_close: pd.Series,
    momentum_days: int = 250,
    vol_days: int = 20,
    vol_target: float = 0.18,
    ann_factor: int = 252,
) -> pd.DataFrame:
    df = pd.concat([cyb_close.rename("cyb"), div_close.rename("div")], axis=1).dropna().sort_index()
    rets = df.pct_change()
    mom = df / df.shift(momentum_days) - 1.0
    vol = rets.rolling(vol_days).std(ddof=1) * np.sqrt(ann_factor)

    me_mask = month_end_mask(df.index)
    rows = []
    for dt in df.index[me_mask]:
        m_cyb, m_div = mom.loc[dt, "cyb"], mom.loc[dt, "div"]
        v_cyb, v_div = vol.loc[dt, "cyb"], vol.loc[dt, "div"]
        if pd.isna(m_cyb) or pd.isna(m_div) or pd.isna(v_cyb) or pd.isna(v_div):
            continue
        winner = "cyb" if m_cyb >= m_div else "div"
        w_vol = float(v_cyb if winner == "cyb" else v_div)
        pos = 1.0 if w_vol <= vol_target else min(1.0, vol_target / w_vol)
        rows.append(
            {
                "date": dt,
                "cyb": pos if winner == "cyb" else 0.0,
                "div": pos if winner == "div" else 0.0,
                "cash": 1.0 - pos,
                "winner": winner,
                "mom_cyb": round(float(m_cyb), 4),
                "mom_div": round(float(m_div), 4),
                "vol_cyb": round(float(v_cyb), 4),
                "vol_div": round(float(v_div), 4),
            }
        )
    return pd.DataFrame(rows).set_index("date")


def backtest(
    cyb_close: pd.Series,
    div_close: pd.Series,
    start_date: str = "2016-02-01",
    end_date: str | None = None,
    cash_annual_yield: float = 0.023,
    fee_rate: float = 0.0,
    momentum_days: int = 250,
    vol_days: int = 20,
    vol_target: float = 0.18,
    ann_factor: int = 252,
) -> dict:
    prices = pd.concat([cyb_close.rename("cyb"), div_close.rename("div")], axis=1).dropna().sort_index()
    signals = generate_signals(
        prices["cyb"], prices["div"], momentum_days=momentum_days, vol_days=vol_days, vol_target=vol_target, ann_factor=ann_factor
    )
    nav, trades = run_monthly_backtest(
        prices,
        signals[["cyb", "div", "cash"]],
        cash_annual_yield=cash_annual_yield,
        fee_rate=fee_rate,
        start_date=start_date,
        end_date=end_date,
    )
    return {
        "name": "创/红 (WB)",
        "metrics": calc_perf_metrics(nav),
        "nav": nav,
        "signals": signals,
        "trades": trades,
    }
