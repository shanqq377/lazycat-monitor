"""
阶段一：5 大策略历史回测对账与量化验收脚本。
验收门槛（v1.1 需求规格书第 5.3 节）：
- 年化收益偏差 <= ±1.5%
- 最大回撤偏差 <= ±2.0%
- 关键切换月与原文一致
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src.fetcher import DataFetcher
from src.strategies import dividend_n5, dividend_v2, marp, rotation_gpt, rotation_wb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _to_series(df: pd.DataFrame, col: str = "close") -> pd.Series:
    s = df.copy()
    s["date"] = pd.to_datetime(s["date"])
    return s.set_index("date")[col].astype(float).sort_index()


def _check_bench(name: str, actual: dict, target_cagr: float, target_dd: float) -> dict:
    cagr = actual.get("cagr", 0.0)
    max_dd = actual.get("max_dd", 0.0)
    cagr_diff = cagr - target_cagr
    dd_diff = max_dd - target_dd
    pass_cagr = abs(cagr_diff) <= 0.015
    pass_dd = abs(dd_diff) <= 0.020
    status = "PASS" if (pass_cagr and pass_dd) else "CHECK"
    print(
        f"[{status}] {name:<18} | "
        f"年化: {cagr*100:6.2f}% (基准 {target_cagr*100:5.2f}%, Δ={cagr_diff*100:+5.2f}%) | "
        f"最大回撤: {max_dd*100:7.2f}% (基准 {target_dd*100:6.2f}%, Δ={dd_diff*100:+5.2f}%) | "
        f"夏普: {actual.get('sharpe', 0):.2f} | 区间: {actual.get('start_date')}..{actual.get('end_date')}"
    )
    return {
        "name": name,
        "status": status,
        "actual": actual,
        "benchmark": {"cagr": target_cagr, "max_dd": target_dd},
        "cagr_diff": round(cagr_diff, 4),
        "dd_diff": round(dd_diff, 4),
    }


def main() -> None:
    print("=== 正在拉取/读取本地缓存数据（非 push2 源）===")
    fetcher = DataFetcher()
    fetcher.get_trade_calendar()

    h00922 = fetcher.get_csindex("H00922", start_date="20100101")
    i000922 = fetcher.get_csindex("000922", start_date="20100101")
    h00300 = fetcher.get_csindex("H00300", start_date="20100101")
    h00905 = fetcher.get_csindex("H00905", start_date="20100101")
    cyb_r = fetcher.get_sz_index("sz399606")
    cbond = fetcher.get_bond_composite_index()
    yields = fetcher.get_bond_yields(start_date="20100101")
    au_spot = fetcher.get_sge_spot("Au99.99")

    # MARP 原文 4 只基金（用于对照）
    f_460300 = fetcher.get_fund_nav("460300")
    f_160119 = fetcher.get_fund_nav("160119")
    f_161119 = fetcher.get_fund_nav("161119")
    f_000216 = fetcher.get_fund_nav("000216")

    s_cyb = _to_series(cyb_r)
    s_div = _to_series(h00922)
    s_div_pe = _to_series(i000922, "pe").dropna()
    s_cn10y = _to_series(yields, "cn_10y").dropna()
    s_cbond = _to_series(cbond)
    s_hs300 = _to_series(h00300)
    s_zz500 = _to_series(h00905)
    s_au = _to_series(au_spot)

    print("\n=== 五大策略回测对账结果 ===")
    report: list[dict] = []

    # 1. 创/红 (WB): 基准 2016.02-2026.12.17 年化 15.49%, 最大回撤 -26.46%
    res_wb = rotation_wb.backtest(s_cyb, s_div, start_date="2016-02-01", end_date="2026-12-17", cash_annual_yield=0.023)
    report.append(_check_bench("1. 创/红 (WB)", res_wb["metrics"], 0.1549, -0.2646))

    # 2. 创/红 (GPT): 基准 2016.02-2026.12.17 年化 23.88%, 最大回撤 -19.71%
    res_gpt = rotation_gpt.backtest(s_cyb, s_div, start_date="2016-02-01", end_date="2026-12-17", fee_rate=0.0005, cash_annual_yield=0.0)
    report.append(_check_bench("2. 创/红 (GPT)", res_gpt["metrics"], 0.2388, -0.1971))

    # 3. 红利 N5: 基准 2016.01.04-2026.12.11 年化 9.78%, 最大回撤 -11.52%
    res_n5 = dividend_n5.backtest(s_div, s_cbond, s_div_pe, s_cn10y, start_date="2016-01-04", end_date="2026-12-11")
    report.append(_check_bench("3. 红利 N5", res_n5["metrics"], 0.0978, -0.1152))

    # 4. 红利 V2: 基准 2016.01.04-2026.12.11 年化 10.10%, 最大回撤 -20.49%
    res_v2 = dividend_v2.backtest(s_div, s_cbond, start_date="2016-01-04", end_date="2026-12-11")
    report.append(_check_bench("4. 红利 V2", res_v2["metrics"], 0.1010, -0.2049))

    # 5. MARP 40:40:20 (用原文 4 只基金累计净值对账 2014-09 起或用黄金现货补齐 2013 后全 2014-01 起)
    marp_fund_px = pd.concat(
        [
            _to_series(f_460300).rename("hs300"),
            _to_series(f_160119).rename("zz500"),
            _to_series(f_161119).rename("bond"),
            _to_series(f_000216).rename("gold"),
        ],
        axis=1,
    ).sort_index().ffill().dropna()
    res_marp_f = marp.backtest(marp_fund_px, start_date="2014-09-01", end_date="2026-11-26", leverage_tiers=[1, 2, 3, 5])

    # 同时用指数版（H00300 + H00905 + 中债新综 + Au99.99/000216）跑 2014-01-01 起
    marp_idx_px = pd.concat(
        [
            s_hs300.rename("hs300"),
            s_zz500.rename("zz500"),
            s_cbond.rename("bond"),
            _to_series(f_000216).rename("gold"),
        ],
        axis=1,
    ).sort_index().ffill().dropna()
    res_marp_idx = marp.backtest(marp_idx_px, start_date="2014-09-01", end_date="2026-11-26", leverage_tiers=[1, 2, 3, 5])

    benches = {"1x": (0.0568, -0.0310), "2x": (0.0644, -0.0588), "3x": (0.0718, -0.1022), "5x": (0.0858, -0.1852)}
    for tier, (bc, bd) in benches.items():
        report.append(_check_bench(f"5. MARP基金 {tier}", res_marp_f["tiers"][tier]["metrics"], bc, bd))

    print("\n=== MARP 指数版参考（2014-09..2026-11）===")
    for tier in ["1x", "2x", "3x", "5x"]:
        m = res_marp_idx["tiers"][tier]["metrics"]
        print(f"       MARP指数 {tier:<3} | 年化: {m['cagr']*100:5.2f}% | 最大回撤: {m['max_dd']*100:6.2f}% | 夏普: {m['sharpe']:.2f}")

    # --- 关键切换月核查 ---
    print("\n=== 创/红 (WB) 关键执行月仓位 ===")
    wb_t = res_wb["trades"].set_index("exec_date")
    for m_prefix in ["2016-06", "2019-09", "2022-02", "2025-01", "2026-07", "2026-10", "2026-12"]:
        sub = wb_t[wb_t.index.str.startswith(m_prefix)]
        if not sub.empty:
            r = sub.iloc[0]
            print(f"  {sub.index[0]} -> 创业板: {r['cyb']*100:5.1f}% | 红利: {r['div']*100:5.1f}% | 现金: {r['cash']*100:5.1f}%")

    print("\n=== 创/红 (GPT) 关键执行月仓位与原因 ===")
    gpt_sig = res_gpt["signals"].copy()
    gpt_sig.index = gpt_sig.index.strftime("%Y-%m-%d")
    for m_prefix in ["2021-01", "2021-03", "2021-12", "2026-06", "2026-09", "2026-11"]:
        sub = gpt_sig[gpt_sig.index.str.startswith(m_prefix)]
        if not sub.empty:
            r = sub.iloc[0]
            print(
                f"  信号日 {sub.index[0]} -> 方向={r['quarter_dir']} | "
                f"创vol={r['vol_cyb']*100:4.1f}% 红vol={r['vol_div']*100:4.1f}% | "
                f"创={r['cyb']*100:5.1f}% 红={r['div']*100:5.1f}% 现={r['cash']*100:5.1f}% | {r['reason']}"
            )

    print("\n=== MARP 40:40:20 (基金版 1x) 2026 年逐月股金合计仓位 ===")
    msig = res_marp_f["base_signals"]
    msig_2026 = msig[msig.index >= "2025-12-01"]
    for dt, r in msig_2026.iterrows():
        print(
            f"  信号日 {dt.strftime('%Y-%m-%d')} -> 300={r['hs300']*100:4.2f}% 500={r['zz500']*100:4.2f}% "
            f"债={r['bond']*100:5.2f}% 金={r['gold']*100:4.2f}% | 股金合计={r['risk_sum']*100:5.2f}%"
        )

    out_path = Path(__file__).resolve().parent.parent / "data" / "backtest_verify_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n对账报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
