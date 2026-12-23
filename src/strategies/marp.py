"""策略 5：MARP 40:40:20 月频多资产风险平价（沪深300:中证500:债:金 = 20:20:40:20）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .common import calc_perf_metrics, month_end_mask, run_monthly_backtest


ASSETS = ["hs300", "zz500", "bond", "gold"]
DEFAULT_BUDGET = np.array([0.20, 0.20, 0.40, 0.20], dtype=float)


def solve_risk_budget(cov: np.ndarray, budget: np.ndarray) -> np.ndarray:
    """求解非负归一化权重向量 w，使得各资产风险贡献占比等于 budget。"""
    n = len(budget)
    b = budget / budget.sum()
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    w0 = (b / vols) / np.sum(b / vols)

    # 先按波动率倒数缩放协方差以提升 SLSQP 数值稳定性
    def obj(w: np.ndarray) -> float:
        port_var = float(w @ cov @ w)
        if port_var <= 1e-18:
            return 1e6
        sigma = np.sqrt(port_var)
        rc = w * (cov @ w) / sigma
        rc_pct = rc / sigma
        return float(np.sum((rc_pct - b) ** 2)) * 1e6

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(1e-6, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = res.x if res.success else w0
    w = np.maximum(w, 0.0)
    return w / w.sum()


def apply_leverage(base_weights: pd.DataFrame, multiplier: float) -> pd.DataFrame:
    """
    非融资型倍率放大规则：
    仅放大股票(hs300, zz500) + 黄金(gold)权重 k 倍；
    - 若放大后合计 <= 1：剩余仓位配债券；
    - 若放大后合计 > 1：债券清零，风险资产按原比例归一化至 100%。
    """
    out = base_weights[ASSETS].copy().astype(float)
    risk_cols = ["hs300", "zz500", "gold"]
    scaled_risk = out[risk_cols] * multiplier
    s = scaled_risk.sum(axis=1)

    for dt in out.index:
        total_r = float(s.loc[dt])
        if total_r <= 1.0:
            for c in risk_cols:
                out.loc[dt, c] = float(scaled_risk.loc[dt, c])
            out.loc[dt, "bond"] = 1.0 - total_r
        else:
            for c in risk_cols:
                out.loc[dt, c] = float(scaled_risk.loc[dt, c]) / total_r
            out.loc[dt, "bond"] = 0.0
    out["cash"] = 0.0
    return out


def generate_signals(
    prices: pd.DataFrame,
    cov_days: int = 250,
    budget: np.ndarray | None = None,
) -> pd.DataFrame:
    b = DEFAULT_BUDGET if budget is None else np.asarray(budget, dtype=float)
    df = prices[ASSETS].sort_index().ffill().dropna()
    rets = df.pct_change().dropna()
    me_mask = month_end_mask(rets.index)

    rows = []
    pos_map = {d: i for i, d in enumerate(rets.index)}
    for dt in rets.index[me_mask]:
        idx = pos_map[dt]
        if idx + 1 < cov_days:
            continue
        win = rets.iloc[idx + 1 - cov_days : idx + 1]
        cov = win.cov().to_numpy(dtype=float) * 252.0
        w = solve_risk_budget(cov, b)
        rows.append(
            {
                "date": dt,
                "hs300": round(float(w[0]), 6),
                "zz500": round(float(w[1]), 6),
                "bond": round(float(w[2]), 6),
                "gold": round(float(w[3]), 6),
                "cash": 0.0,
                "risk_sum": round(float(w[0] + w[1] + w[3]), 6),
            }
        )
    return pd.DataFrame(rows).set_index("date")


def backtest(
    prices: pd.DataFrame,
    start_date: str = "2014-01-01",
    end_date: str | None = None,
    cov_days: int = 250,
    leverage_tiers: list[int] | None = None,
    budget: np.ndarray | None = None,
) -> dict:
    tiers = leverage_tiers or [1, 2, 3, 5]
    px = prices[ASSETS].sort_index().ffill().dropna()
    base_sig = generate_signals(px, cov_days=cov_days, budget=budget)

    results = {}
    for k in tiers:
        sig_k = apply_leverage(base_sig, float(k))
        nav_k, trades_k = run_monthly_backtest(
            px, sig_k, cash_annual_yield=0.0, fee_rate=0.0, start_date=start_date, end_date=end_date
        )
        results[f"{k}x"] = {
            "metrics": calc_perf_metrics(nav_k),
            "nav": nav_k,
            "trades": trades_k,
        }
    return {
        "name": "MARP 40:40:20",
        "base_signals": base_sig,
        "tiers": results,
    }
