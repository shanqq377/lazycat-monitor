"""
懒猫指标监控与策略信号系统 — 统一主入口。
支持模式：
- --mode main  : 交易日 21:30 主跑（刷新最新数据、计算指标与5大策略、生成简报与看板）
- --mode retry : 次日 08:30 补跑（仅当存在 T+0 滞后时重跑并触发修正通知）
- --mode local : 本地快速运行（优先复用本地缓存，可用 --refresh 强制拉新）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.calendar_utils import TradeCalendar
from src.fetcher import DataFetcher
from src.funnel_indicators import compute_all_indicators
from src.mailer import build_subject, render_email_html, send_smtp_html, should_send_mail
from src.render_report import DOCS_DATA_DIR, render_obsidian_markdown, write_indicator_series_json, write_snapshot_json
from src.strategies import dividend_n5, dividend_v2, marp, rotation_gpt, rotation_wb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _to_series(df: pd.DataFrame, col: str = "close") -> pd.Series:
    s = df[["date", col]].dropna().copy()
    s["date"] = pd.to_datetime(s["date"])
    return s.set_index("date")[col].astype(float).sort_index()


def _downsample_nav(nav: pd.Series) -> list[dict[str, Any]]:
    """按周频下采样净值曲线，保持前端 JSON 轻量化（防 Git 膨胀）。"""
    w = nav.resample("W-FRI").last().dropna()
    if not nav.empty and (w.empty or w.index[-1] != nav.index[-1]):
        w = pd.concat([w, nav.iloc[[-1]]])
    return [{"date": dt.strftime("%Y-%m-%d"), "nav": round(float(val), 4)} for dt, val in w.items()]


def _fmt_delta(prev_w: dict[str, float], cur_w: dict[str, float], labels: dict[str, str], min_delta: float = 0.01) -> str:
    parts = []
    for k, label in labels.items():
        d = cur_w.get(k, 0.0) - prev_w.get(k, 0.0)
        if abs(d) >= min_delta:
            parts.append(f"{label} {d*100:+.1f}%")
    if not parts:
        return "无明显变动（微调<1%可忽略）"
    return " / ".join(parts)


def build_strategies_snapshot(
    data: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    is_month_end: bool,
    t0_all_fresh: bool,
) -> list[dict[str, Any]]:
    etf = cfg.get("etf_mapping", {})
    min_delta = float(cfg.get("system", {}).get("min_rebalance_delta", 0.01))

    s_cyb = _to_series(data["399606"])
    s_div = _to_series(data["H00922"])
    s_div_pe = _to_series(data["000922"], "pe")
    s_cn10y = _to_series(data["yields"], "cn_10y")
    s_cbond = _to_series(data["cbond"])

    # 月末调仓硬保护：月末若 T+0 数据滞后，强制输出待补数
    if is_month_end and not t0_all_fresh:
        status_label = "⚠️ 待补数，暂缓调仓"
    elif is_month_end:
        status_label = "📌 正式调仓指令"
    else:
        status_label = "月中预演"

    out: list[dict[str, Any]] = []

    # 1. 创/红 (WB)
    wb_cfg = cfg["strategies"]["rotation_wb"]
    res_wb = rotation_wb.backtest(
        s_cyb,
        s_div,
        start_date="2016-02-01",
        cash_annual_yield=float(wb_cfg["cash_annual_yield"]),
        momentum_days=int(wb_cfg["momentum_days"]),
        vol_days=int(wb_cfg["vol_days"]),
        vol_target=float(wb_cfg["vol_target"]),
    )
    sig_wb = res_wb["signals"]
    cur, prev = sig_wb.iloc[-1], sig_wb.iloc[-2]
    out.append(
        {
            "key": "rotation_wb",
            "name": "创/红 (WB)",
            "status_label": status_label,
            "signal_date": sig_wb.index[-1].strftime("%Y-%m-%d"),
            "target_summary": (
                f"创业板({etf['cyb']['code']}) {cur['cyb']*100:.1f}% ｜ "
                f"中证红利({etf['dividend']['code']}) {cur['div']*100:.1f}% ｜ "
                f"现金({etf['cash']['code']}) {cur['cash']*100:.1f}%"
            ),
            "delta_summary": _fmt_delta(prev.to_dict(), cur.to_dict(), {"cyb": "创", "div": "红", "cash": "现"}, min_delta),
            "factor_summary": f"250日动量: 创 {cur['mom_cyb']*100:+.1f}% vs 红 {cur['mom_div']*100:+.1f}% ｜ 20日波动: 创 {cur['vol_cyb']*100:.1f}% / 红 {cur['vol_div']*100:.1f}%",
            "metrics": res_wb["metrics"],
            "nav_curve": _downsample_nav(res_wb["nav"]),
        }
    )

    # 2. 创/红 (GPT)
    gpt_cfg = cfg["strategies"]["rotation_gpt"]
    res_gpt = rotation_gpt.backtest(
        s_cyb,
        s_div,
        start_date="2016-02-01",
        fee_rate=float(gpt_cfg["fee_rate"]),
        cash_annual_yield=float(gpt_cfg["cash_annual_yield"]),
        vol_days=int(gpt_cfg["vol_days"]),
        vol_threshold=float(gpt_cfg["vol_threshold"]),
        div_ma_months=int(gpt_cfg["dividend_ma_months"]),
        div_ret_months=int(gpt_cfg["dividend_ret_months"]),
    )
    sig_gpt = res_gpt["signals"]
    cur, prev = sig_gpt.iloc[-1], sig_gpt.iloc[-2]
    out.append(
        {
            "key": "rotation_gpt",
            "name": "创/红 (GPT)",
            "status_label": status_label,
            "signal_date": sig_gpt.index[-1].strftime("%Y-%m-%d"),
            "target_summary": (
                f"创业板({etf['cyb']['code']}) {cur['cyb']*100:.0f}% ｜ "
                f"中证红利({etf['dividend']['code']}) {cur['div']*100:.0f}% ｜ "
                f"现金({etf['cash']['code']}) {cur['cash']*100:.0f}%"
            ),
            "delta_summary": _fmt_delta(prev.to_dict(), cur.to_dict(), {"cyb": "创", "div": "红", "cash": "现"}, min_delta),
            "factor_summary": f"季度方向={cur['quarter_dir']} ｜ 20日波动: 创 {cur['vol_cyb']*100:.1f}% / 红 {cur['vol_div']*100:.1f}% ｜ 红利走弱={cur['div_weak']} ｜ {cur['reason']}",
            "metrics": res_gpt["metrics"],
            "nav_curve": _downsample_nav(res_gpt["nav"]),
        }
    )

    # 3. 红利 N5
    n5_cfg = cfg["strategies"]["dividend_n5"]
    res_n5 = dividend_n5.backtest(
        s_div,
        s_cbond,
        s_div_pe,
        s_cn10y,
        start_date="2016-01-04",
        lookback_days=int(n5_cfg["lookback_days"]),
        ma_days=int(n5_cfg["ma_days"]),
    )
    sig_n5 = res_n5["signals"]
    cur, prev = sig_n5.iloc[-1], sig_n5.iloc[-2]
    out.append(
        {
            "key": "dividend_n5",
            "name": "红利 N5",
            "status_label": status_label,
            "signal_date": sig_n5.index[-1].strftime("%Y-%m-%d"),
            "target_summary": f"中证红利({etf['dividend']['code']}) {cur['div']*100:.1f}% ｜ 债券({etf['bond']['code']}) {cur['bond']*100:.1f}%",
            "delta_summary": _fmt_delta(prev.to_dict(), cur.to_dict(), {"div": "红利", "bond": "债"}, min_delta),
            "factor_summary": f"ERP分位 p1={cur['p1_erp_pct']*100:.1f}% (A={cur['A']:.2f}, 折扣E={cur['E']:.2f}) ｜ 120日偏离分位 p2={cur['p2_bias_pct']*100:.1f}% (B={cur['B']:.2f})",
            "metrics": res_n5["metrics"],
            "nav_curve": _downsample_nav(res_n5["nav"]),
        }
    )

    # 4. 红利 V2
    v2_cfg = cfg["strategies"]["dividend_v2"]
    res_v2 = dividend_v2.backtest(
        s_div,
        s_cbond,
        start_date="2016-01-04",
        lookback_days=int(v2_cfg["lookback_days"]),
        ma_days=int(v2_cfg["ma_days"]),
    )
    sig_v2 = res_v2["signals"]
    cur, prev = sig_v2.iloc[-1], sig_v2.iloc[-2]
    out.append(
        {
            "key": "dividend_v2",
            "name": "红利 V2",
            "status_label": status_label,
            "signal_date": sig_v2.index[-1].strftime("%Y-%m-%d"),
            "target_summary": f"中证红利({etf['dividend']['code']}) {cur['div']*100:.1f}% ｜ 债券({etf['bond']['code']}) {cur['bond']*100:.1f}%",
            "delta_summary": _fmt_delta(prev.to_dict(), cur.to_dict(), {"div": "红利", "bond": "债"}, min_delta),
            "factor_summary": f"120日均线偏离 {cur['bias_120']*100:+.2f}% ｜ 5年分位 p2={cur['p2_bias_pct']*100:.1f}%",
            "metrics": res_v2["metrics"],
            "nav_curve": _downsample_nav(res_v2["nav"]),
        }
    )

    # 5. MARP 40:40:20（使用原文4基金累计净值对账口径）
    marp_cfg = cfg["strategies"]["marp"]
    tiers = [int(x) for x in marp_cfg.get("leverage_tiers", [1, 2, 3, 5])]
    marp_px = pd.concat(
        [
            _to_series(data["fund_460300"]).rename("hs300"),
            _to_series(data["fund_160119"]).rename("zz500"),
            _to_series(data["fund_161119"]).rename("bond"),
            _to_series(data["fund_000216"]).rename("gold"),
        ],
        axis=1,
        sort=True,
    ).ffill().dropna()
    res_marp = marp.backtest(marp_px, start_date="2014-09-01", cov_days=int(marp_cfg["cov_days"]), leverage_tiers=tiers)
    base_sig = res_marp["base_signals"]
    cur_1x, prev_1x = base_sig.iloc[-1], base_sig.iloc[-2]
    tier_strs = []
    for k in tiers:
        sk = marp.apply_leverage(base_sig.iloc[[-1]], float(k)).iloc[0]
        tier_strs.append(
            f"{k}x[300:{sk['hs300']*100:.1f}% 500:{sk['zz500']*100:.1f}% 债:{sk['bond']*100:.1f}% 金:{sk['gold']*100:.1f}%]"
        )
    out.append(
        {
            "key": "marp",
            "name": "MARP 40:40:20",
            "status_label": status_label,
            "signal_date": base_sig.index[-1].strftime("%Y-%m-%d"),
            "target_summary": " ｜ ".join(tier_strs),
            "delta_summary": _fmt_delta(
                prev_1x.to_dict(), cur_1x.to_dict(), {"hs300": "300", "zz500": "500", "bond": "债", "gold": "金"}, 0.002
            )
            + " (1x基准)",
            "factor_summary": f"1x股金合计={cur_1x['risk_sum']*100:.2f}% (300:{cur_1x['hs300']*100:.2f}% / 500:{cur_1x['zz500']*100:.2f}% / 金:{cur_1x['gold']*100:.2f}% / 债:{cur_1x['bond']*100:.2f}%)",
            "extra_note": etf.get("bond", {}).get("note", ""),
            "metrics": res_marp["tiers"]["1x"]["metrics"],
            "nav_curve": _downsample_nav(res_marp["tiers"]["1x"]["nav"]),
        }
    )

    return out


def run_pipeline(
    mode: str = "local",
    force_refresh: bool = False,
    send_mail: bool = False,
    force_run_holiday: bool = False,
) -> dict[str, Any] | None:
    cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    fetcher = DataFetcher(force_refresh=force_refresh)

    cal_df = fetcher.get_trade_calendar()
    cal = TradeCalendar(cal_df["date"].tolist())
    today = date.today()

    # main 模式下若当天非 A 股交易日（周末/法定节假日），自动跳过
    if mode == "main" and not force_run_holiday and not cal.is_trade_date(today):
        print(f"[SKIP] {today.isoformat()} 非 A 股交易日，跳过主跑。")
        return None

    day_info = cal.describe_day()
    latest_td = pd.Timestamp(day_info["trade_date"]).date()
    prev_td = cal.latest_trade_date_on_or_before(latest_td - pd.Timedelta(days=1))

    # retry 补跑模式：检查昨晚是否已 T+0 全部齐备，若齐备则仅静默更新不重发邮件
    prev_snap_path = DOCS_DATA_DIR / "latest_snapshot.json"
    is_retry_fix = False
    if mode == "retry" and prev_snap_path.exists():
        try:
            prev_snap = json.loads(prev_snap_path.read_text(encoding="utf-8"))
            prev_td_str = prev_snap.get("calendar", {}).get("trade_date")
            prev_fresh = bool(prev_snap.get("sla", {}).get("t0_all_fresh", False))
            if prev_td_str == day_info["trade_date"] and prev_fresh:
                print(f"[SKIP-MAIL] 昨晚 ({prev_td_str}) T+0 核心数据已全部最新，本次 08:30 补跑快速退出。")
                return prev_snap
            is_retry_fix = True
        except Exception:
            is_retry_fix = True

    print(f"=== 懒猫指标监控系统 [{mode}] | 最新交易日 {day_info['trade_date']} ===")

    data: dict[str, pd.DataFrame] = {}

    def _safe_load(key: str, fn) -> None:
        try:
            data[key] = fn()
        except Exception as e:
            print(f"[WARN] 加载 {key} 失败: {e}")
            data[key] = pd.DataFrame()

    # 核心指数与估值（930950 偏股基金指数依赖净值结算，按 T+1 SLA）
    for code in ("000001", "000300", "000852", "000985", "000922", "H00922", "H00300", "H00905", "930950"):
        sla = "T+1" if code == "930950" else "T+0"
        _safe_load(code, lambda c=code, s=sla: fetcher.get_csindex(c, start_date="20100101", sla=s))
    for sym, k in [("sz399606", "399606"), ("sz399006", "399006"), ("sz399370", "399370"), ("sz399371", "399371")]:
        _safe_load(k, lambda s=sym: fetcher.get_sz_index(s))

    _safe_load("cbond", fetcher.get_bond_composite_index)
    _safe_load("yields", lambda: fetcher.get_bond_yields(start_date="20100101"))
    _safe_load("csindex_val_000922", lambda: fetcher.get_csindex_valuation("000922"))
    _safe_load("margin_account_info", fetcher.get_margin_info)
    _safe_load("market_cap_monthly", fetcher.get_market_cap_monthly)
    _safe_load("household_deposit", fetcher.get_household_deposit)
    _safe_load("HSTECH", lambda: fetcher.get_hk_index("HSTECH"))
    _safe_load("Au99.99", lambda: fetcher.get_sge_spot("Au99.99"))
    _safe_load("Ag(T+D)", lambda: fetcher.get_sge_spot("Ag(T+D)"))
    _safe_load("sw_l1_amounts", fetcher.get_sw_industry_amounts)

    for code in ("460300", "160119", "161119", "000216"):
        _safe_load(f"fund_{code}", lambda c=code: fetcher.get_fund_nav(c))

    sla_report = fetcher.evaluate_sla(latest_td, prev_td, cfg.get("sla"))
    funnel = compute_all_indicators(data, cfg, is_month_end=day_info["is_month_end"])
    indicator_series = funnel.pop("series", {})
    strategies = build_strategies_snapshot(
        data, cfg, is_month_end=day_info["is_month_end"], t0_all_fresh=sla_report["t0_all_fresh"]
    )

    snapshot = {
        "calendar": day_info,
        "sla": sla_report,
        "funnel": funnel,
        "strategies": strategies,
    }

    json_path = write_snapshot_json(snapshot)
    series_path = write_indicator_series_json(indicator_series)
    md_path = render_obsidian_markdown(snapshot)
    print(f"[OK] 快照已写入: {json_path}")
    print(f"[OK] 指标历史曲线已写入: {series_path} ({len(indicator_series)} 项)")
    print(f"[OK] 简报已写入: {md_path}")
    print(
        f"[OK] 水温: {funnel['temperature']['temp_4f']}° (去ERP {funnel['temperature']['temp_3f_ex_erp']}°) | "
        f"告警数: {len(funnel['alerts'])} | T+0健康: {sla_report['t0_all_fresh']}"
    )

    if send_mail:
        mail_mode = str(cfg.get("system", {}).get("mail_mode", "daily"))
        ok_send, reason = should_send_mail(snapshot, mail_mode=mail_mode, is_retry_fix=is_retry_fix)
        if ok_send:
            subj = build_subject(snapshot, is_retry_fix=is_retry_fix)
            html = render_email_html(snapshot, dashboard_url=os.environ.get("DASHBOARD_URL", ""))
            send_smtp_html(subj, html)
            print(f"[OK] 邮件已发送 ({reason}): {subj}")
        else:
            print(f"[INFO] 跳过发邮件: {reason}")

    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="懒猫指标监控与策略信号系统")
    parser.add_argument("--mode", choices=["main", "retry", "local"], default="local")
    parser.add_argument("--refresh", action="store_true", help="强制联网增量刷新")
    parser.add_argument("--send-mail", action="store_true", help="启用 SMTP 邮件推送")
    parser.add_argument("--force-run", action="store_true", help="忽略非交易日跳过（用于手动测试）")
    args = parser.parse_args()
    run_pipeline(
        mode=args.mode,
        force_refresh=(args.refresh or args.mode in ("main", "retry")),
        send_mail=args.send_mail,
        force_run_holiday=args.force_run,
    )


if __name__ == "__main__":
    main()
