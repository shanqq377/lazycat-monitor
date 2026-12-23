"""策略 2：创/红 (GPT) 季末定方向 + 月末双 30% 波动闸门 + 红利走弱半仓保护。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import calc_perf_metrics, month_end_mask, run_monthly_backtest


def generate_signals(
    cyb_close: pd.Series,
    div_close: pd.Series,
    vol_days: int = 20,
    vol_threshold: float = 0.30,
    div_ma_months: int = 10,
    div_ret_months: int = 6,
    ann_factor: int = 252,
) -> pd.DataFrame:
    df = pd.concat([cyb_close.rename("cyb"), div_close.rename("div")], axis=1).dropna().sort_index()
    rets = df.pct_change()
    vol = rets.rolling(vol_days).std(ddof=1) * np.sqrt(ann_factor)

    me_mask = month_end_mask(df.index)
    me_df = df.loc[me_mask].copy()
    me_ret_12m = me_df / me_df.shift(12) - 1.0
    div_ret_6m = me_df["div"] / me_df["div"].shift(div_ret_months) - 1.0
    div_ma_10m = me_df["div"].rolling(div_ma_months).mean()

    quarter_dir: str | None = None
    rows = []

    for dt in me_df.index:
        # 第一层：季度末 (3/6/9/12) 定方向，非季末沿用
        if dt.month in (3, 6, 9, 12):
            r12_c = me_ret_12m.loc[dt, "cyb"]
            r12_d = me_ret_12m.loc[dt, "div"]
            if pd.notna(r12_c) and pd.notna(r12_d):
                quarter_dir = "cyb" if r12_c >= r12_d else "div"

        v_cyb = vol.loc[dt, "cyb"]
        v_div = vol.loc[dt, "div"]
        d_ma10 = div_ma_10m.loc[dt]
        d_r6 = div_ret_6m.loc[dt]

        if quarter_dir is None or pd.isna(v_cyb) or pd.isna(v_div) or pd.isna(d_ma10) or pd.isna(d_r6):
            continue

        # 第二层：月末风控闸门（严格按流程图顺序）
        d_close = float(me_df.loc[dt, "div"])
        div_weak = (d_close < float(d_ma10)) and (float(d_r6) < 0.0)

        if float(v_cyb) >= vol_threshold and float(v_div) >= vol_threshold:
            w_cyb, w_div, w_cash = 0.0, 0.0, 1.0
            reason = "双波动≥30%，全现金"
        elif quarter_dir == "cyb" and float(v_cyb) < vol_threshold:
            w_cyb, w_div, w_cash = 1.0, 0.0, 0.0
            reason = "方向创且波动<30%，满仓创"
        else:
            if div_weak:
                w_cyb, w_div, w_cash = 0.0, 0.5, 0.5
                reason = "转查红利且走弱，半仓红利"
            else:
                w_cyb, w_div, w_cash = 0.0, 1.0, 0.0
                reason = "转查红利未走弱，满仓红利"

        rows.append(
            {
                "date": dt,
                "cyb": w_cyb,
                "div": w_div,
                "cash": w_cash,
                "quarter_dir": quarter_dir,
                "ret12m_cyb": round(float(me_ret_12m.loc[dt, "cyb"]), 4) if pd.notna(me_ret_12m.loc[dt, "cyb"]) else None,
                "ret12m_div": round(float(me_ret_12m.loc[dt, "div"]), 4) if pd.notna(me_ret_12m.loc[dt, "div"]) else None,
                "vol_cyb": round(float(v_cyb), 4),
                "vol_div": round(float(v_div), 4),
                "div_weak": bool(div_weak),
                "div_ret6m": round(float(d_r6), 4),
                "reason": reason,
            }
        )
    return pd.DataFrame(rows).set_index("date")


def backtest(
    cyb_close: pd.Series,
    div_close: pd.Series,
    start_date: str = "2016-02-01",
    end_date: str | None = None,
    fee_rate: float = 0.0005,
    cash_annual_yield: float = 0.0,
    vol_days: int = 20,
    vol_threshold: float = 0.30,
    div_ma_months: int = 10,
    div_ret_months: int = 6,
    ann_factor: int = 252,
) -> dict:
    prices = pd.concat([cyb_close.rename("cyb"), div_close.rename("div")], axis=1).dropna().sort_index()
    signals = generate_signals(
        prices["cyb"],
        prices["div"],
        vol_days=vol_days,
        vol_threshold=vol_threshold,
        div_ma_months=div_ma_months,
        div_ret_months=div_ret_months,
        ann_factor=ann_factor,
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
        "name": "创/红 (GPT)",
        "metrics": calc_perf_metrics(nav),
        "nav": nav,
        "signals": signals,
        "trades": trades,
    }
