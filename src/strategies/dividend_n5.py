"""策略 3：红利 N5（估值 ERP 5年分位 + 120日均线偏离度 5年分位 + 估值折扣 E）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import calc_perf_metrics, month_end_mask, run_monthly_backtest


def _rolling_pct_rank(s: pd.Series, window: int) -> pd.Series:
    """滚动百分位（当前值 <= 窗口内值的比例），正序 [0, 1]。"""
    return s.rolling(window, min_periods=min(window, 250)).rank(pct=True)


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def generate_signals(
    div_close: pd.Series,
    div_pe: pd.Series,
    cn_10y_pct: pd.Series,
    lookback_days: int = 1250,
    ma_days: int = 120,
) -> pd.DataFrame:
    df = pd.concat(
        [div_close.rename("div"), div_pe.rename("pe"), cn_10y_pct.rename("cn10y")],
        axis=1,
    ).sort_index()
    df["cn10y"] = df["cn10y"].ffill()
    df = df.dropna(subset=["div", "pe", "cn10y"])

    # ERP = 1/PE - 10Y国债收益率(小数)
    erp = 1.0 / df["pe"] - df["cn10y"] / 100.0
    ma = df["div"].rolling(ma_days).mean()
    bias = df["div"] / ma - 1.0

    p1 = _rolling_pct_rank(erp, lookback_days)
    p2 = _rolling_pct_rank(bias, lookback_days)

    me_mask = month_end_mask(df.index)
    rows = []
    for dt in df.index[me_mask]:
        v_p1 = p1.loc[dt]
        v_p2 = p2.loc[dt]
        if pd.isna(v_p1) or pd.isna(v_p2):
            continue
        f_p1, f_p2 = float(v_p1), float(v_p2)
        a = _clip01((f_p1 - 0.25) / 0.50)
        b = _clip01((0.75 - f_p2) / 0.50)
        e = _clip01((f_p1 - 0.30) / 0.40)
        w_div = min(a, b) * e
        rows.append(
            {
                "date": dt,
                "div": round(w_div, 6),
                "bond": round(1.0 - w_div, 6),
                "cash": 0.0,
                "p1_erp_pct": round(f_p1, 4),
                "p2_bias_pct": round(f_p2, 4),
                "erp": round(float(erp.loc[dt]), 4),
                "bias_120": round(float(bias.loc[dt]), 4),
                "A": round(a, 4),
                "B": round(b, 4),
                "E": round(e, 4),
            }
        )
    return pd.DataFrame(rows).set_index("date")


def backtest(
    div_close: pd.Series,
    bond_close: pd.Series,
    div_pe: pd.Series,
    cn_10y_pct: pd.Series,
    start_date: str = "2016-01-04",
    end_date: str | None = None,
    lookback_days: int = 1250,
    ma_days: int = 120,
    fee_rate: float = 0.0,
) -> dict:
    prices = pd.concat([div_close.rename("div"), bond_close.rename("bond")], axis=1).sort_index().ffill().dropna()
    signals = generate_signals(div_close, div_pe, cn_10y_pct, lookback_days=lookback_days, ma_days=ma_days)
    nav, trades = run_monthly_backtest(
        prices,
        signals[["div", "bond", "cash"]],
        cash_annual_yield=0.0,
        fee_rate=fee_rate,
        start_date=start_date,
        end_date=end_date,
    )
    return {
        "name": "红利 N5",
        "metrics": calc_perf_metrics(nav),
        "nav": nav,
        "signals": signals,
        "trades": trades,
    }
