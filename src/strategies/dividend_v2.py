"""策略 4：红利 V2（纯 120 日半年线偏离度 5 年分位波段）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import calc_perf_metrics, month_end_mask, run_monthly_backtest


def generate_signals(
    div_close: pd.Series,
    lookback_days: int = 1250,
    ma_days: int = 120,
) -> pd.DataFrame:
    s = div_close.dropna().sort_index()
    ma = s.rolling(ma_days).mean()
    bias = s / ma - 1.0
    p2 = bias.rolling(lookback_days, min_periods=min(lookback_days, 250)).rank(pct=True)

    me_mask = month_end_mask(s.index)
    rows = []
    for dt in s.index[me_mask]:
        v_p2 = p2.loc[dt]
        if pd.isna(v_p2):
            continue
        f_p2 = float(v_p2)
        w_div = float(np.clip((0.75 - f_p2) / 0.50, 0.0, 1.0))
        rows.append(
            {
                "date": dt,
                "div": round(w_div, 6),
                "bond": round(1.0 - w_div, 6),
                "cash": 0.0,
                "p2_bias_pct": round(f_p2, 4),
                "bias_120": round(float(bias.loc[dt]), 4),
            }
        )
    return pd.DataFrame(rows).set_index("date")


def backtest(
    div_close: pd.Series,
    bond_close: pd.Series,
    start_date: str = "2016-01-04",
    end_date: str | None = None,
    lookback_days: int = 1250,
    ma_days: int = 120,
    fee_rate: float = 0.0,
) -> dict:
    prices = pd.concat([div_close.rename("div"), bond_close.rename("bond")], axis=1).sort_index().ffill().dropna()
    signals = generate_signals(div_close, lookback_days=lookback_days, ma_days=ma_days)
    nav, trades = run_monthly_backtest(
        prices,
        signals[["div", "bond", "cash"]],
        cash_annual_yield=0.0,
        fee_rate=fee_rate,
        start_date=start_date,
        end_date=end_date,
    )
    return {
        "name": "红利 V2",
        "metrics": calc_perf_metrics(nav),
        "nav": nav,
        "signals": signals,
        "trades": trades,
    }
