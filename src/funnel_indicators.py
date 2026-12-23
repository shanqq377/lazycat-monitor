"""
四层过滤漏斗（L1–L3）+ 跨资产辅助指标计算与红绿灯告警引擎。
严格遵循 v1.1 需求规格书第 3 节全部程序化口径。
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd


def _to_series(df: pd.DataFrame | None, col: str = "close") -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype=float)
    s = df[["date", col]].dropna().copy()
    s["date"] = pd.to_datetime(s["date"])
    return s.set_index("date")[col].astype(float).sort_index()


def _pct_rank_latest(series: pd.Series, window: int) -> float | None:
    s = series.dropna()
    if len(s) < 20:
        return None
    tail = s.iloc[-window:] if len(s) > window else s
    return float((tail <= tail.iloc[-1]).mean() * 100.0)


def _calc_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = (dif - dea) * 2.0
    return pd.DataFrame({"dif": dif, "dea": dea, "hist": hist}, index=close.index)


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _light_entry(
    layer: str,
    name: str,
    value_str: str,
    light: str,  # green / yellow / red / blue / purple / neutral
    rule: str,
    detail: str = "",
    status_text: str = "",
    indicator_id: str = "",
) -> dict[str, Any]:
    default_text = {
        "green": "机会",
        "yellow": "提醒",
        "red": "警戒",
        "blue": "大盘/成长",
        "purple": "小盘/价值",
        "neutral": "中性",
    }
    return {
        "id": indicator_id,
        "layer": layer,
        "name": name,
        "value": value_str,
        "light": light,
        "status_text": status_text or default_text.get(light, "中性"),
        "rule": rule,
        "detail": detail,
    }


def _pack_series(
    title: str,
    series_list: list[tuple[str, pd.Series, str | None, bool]],
    unit: str = "",
    freq: str = "W-FRI",
    start: str = "2015-01-01",
    decimals: int = 2,
    mark_lines: list[dict[str, Any]] | None = None,
    chart_type: str = "line",
) -> dict[str, Any]:
    """将多条历史时间序列下采样并对齐为前端 ECharts 轻量结构。"""
    resampled: list[tuple[str, pd.Series, str | None, bool]] = []
    for name, s, color, dashed in series_list:
        s_clean = s.dropna().sort_index()
        if s_clean.empty:
            continue
        s_clean = s_clean.loc[start:] if start else s_clean
        if s_clean.empty:
            continue
        if freq:
            w = s_clean.resample(freq).last().dropna()
            if w.empty or w.index[-1] != s_clean.index[-1]:
                w = pd.concat([w, s_clean.iloc[[-1]]])
        else:
            w = s_clean
        resampled.append((name, w, color, dashed))

    if not resampled:
        return {}

    all_idx = sorted({dt for _, w, _, _ in resampled for dt in w.index})
    idx = pd.DatetimeIndex(all_idx)
    dates = [d.strftime("%Y-%m-%d") for d in idx]
    packed = []
    for name, w, color, dashed in resampled:
        aligned = w.reindex(idx)
        vals = [round(float(v), decimals) if pd.notna(v) else None for v in aligned]
        item: dict[str, Any] = {"name": name, "data": vals}
        if color:
            item["color"] = color
        if dashed:
            item["dashed"] = True
        packed.append(item)

    return {
        "title": title,
        "unit": unit,
        "chart_type": chart_type,
        "dates": dates,
        "series": packed,
        "mark_lines": mark_lines or [],
    }


def compute_all_indicators(
    data: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    is_month_end: bool = False,
) -> dict[str, Any]:
    """
    计算 L1–L3 全部指标、双口径综合水温（含历史曲线）以及红绿灯告警列表。
    """
    alerts: list[dict[str, Any]] = []
    series_map: dict[str, dict[str, Any]] = {}
    l1_cfg = cfg.get("l1_temperature", {})
    lookback_days = int(l1_cfg.get("lookback_years", 10)) * 250
    weights_cfg = l1_cfg.get("weights", {"erp": 0.25, "fund_3y_cagr": 0.25, "deposit_to_mcap": 0.25, "index_pe": 0.25})
    l2_cfg = cfg.get("l2_rules", {})
    ma60_days = int(l2_cfg.get("ma60_confirm_days", 3))
    div_dd_mode = str(l2_cfg.get("dividend_drawdown_mode", "ath"))
    div_min_yield = float(l2_cfg.get("dividend_min_yield", 0.04))
    l3_cfg = cfg.get("l3_industries", {})

    # 常用序列
    s_sh = _to_series(data.get("000001"), "close")
    s_hs300 = _to_series(data.get("000300"), "close")
    s_zz1000 = _to_series(data.get("000852"), "close")
    s_zzall = _to_series(data.get("000985"), "close")
    s_zzall_amt = _to_series(data.get("000985"), "amount")
    s_cyb = _to_series(data.get("399006"), "close")
    s_h00922 = _to_series(data.get("H00922"), "close")
    s_930950 = _to_series(data.get("930950"), "close")
    s_cni_g = _to_series(data.get("399370"), "close")
    s_cni_v = _to_series(data.get("399371"), "close")

    pe_hs300 = _to_series(data.get("000300"), "pe")
    pe_sh = _to_series(data.get("000001"), "pe")
    pe_zzall = _to_series(data.get("000985"), "pe")

    cn10y = _to_series(data.get("yields"), "cn_10y")
    us10y = _to_series(data.get("yields"), "us_10y")

    # ==================================================================
    # L1：大周期定水位（四大金刚 + 双口径综合水温）
    # ==================================================================
    l1_items: list[dict[str, Any]] = []

    # 1) 股债性价比 ERP (沪深300)
    erp_df = pd.concat([pe_hs300.rename("pe"), cn10y.rename("cn10y")], axis=1).sort_index()
    erp_df["cn10y"] = erp_df["cn10y"].ffill()
    erp_df = erp_df.dropna()
    erp_series = 1.0 / erp_df["pe"] - erp_df["cn10y"] / 100.0
    erp_val = float(erp_series.iloc[-1]) if not erp_series.empty else None
    erp_pct = _pct_rank_latest(erp_series, lookback_days) if erp_val is not None else None
    score_erp = (100.0 - erp_pct) if erp_pct is not None else None  # 反向：ERP越高越冷
    erp_light, erp_label = "neutral", "合理区间"
    if erp_pct is not None:
        if erp_pct >= 75.0:
            erp_light, erp_label = "green", "高性价比"
        elif erp_pct < 25.0:
            erp_light, erp_label = "red", "低性价比"
    l1_erp = _light_entry(
        "L1",
        "股债性价比 (沪深300 ERP)",
        f"{erp_val*100:.2f}% (分位 {erp_pct:.1f}%)" if erp_val is not None and erp_pct is not None else "N/A",
        erp_light,
        "≥75%分位绿灯 / <25%分位红灯",
        "低利率环境下易偏冷钝化，请与绝对PE及去ERP水温并列对照",
        status_text=erp_label,
        indicator_id="l1_erp",
    )
    l1_items.append(l1_erp)
    if not erp_series.empty:
        series_map["l1_erp"] = _pack_series(
            "股债性价比 (沪深300 ERP %)",
            [("沪深300 ERP(%)", erp_series * 100.0, "#1d4ed8", False)],
            unit="%",
            decimals=2,
        )

    # 2) 偏股基金 3 年滚动年化收益 (930950)
    fund_3y = (s_930950 / s_930950.shift(750)) ** (1.0 / 3.0) - 1.0
    fund_3y = fund_3y.dropna()
    f3y_val = float(fund_3y.iloc[-1]) if not fund_3y.empty else None
    f3y_pct = _pct_rank_latest(fund_3y, lookback_days) if f3y_val is not None else None
    score_f3y = f3y_pct  # 正向
    f3y_light, f3y_label = "neutral", "温和区间"
    if f3y_val is not None:
        if f3y_val <= 0.0:
            f3y_light, f3y_label = "green", "底部区间"
        elif f3y_val >= 0.30:
            f3y_light, f3y_label = "red", "顶部警戒"
        elif f3y_val >= 0.20:
            f3y_light, f3y_label = "yellow", "偏热转守"
    l1_f3y = _light_entry(
        "L1",
        "偏股基金3年滚动年化 (930950)",
        f"{f3y_val*100:+.2f}% (分位 {f3y_pct:.1f}%)" if f3y_val is not None and f3y_pct is not None else "N/A",
        f3y_light,
        "≤0%绿灯 / 20~25%黄灯转守 / ≥30%红灯顶部",
        status_text=f3y_label,
        indicator_id="l1_fund_3y",
    )
    l1_items.append(l1_f3y)
    if not fund_3y.empty:
        series_map["l1_fund_3y"] = _pack_series(
            "偏股基金指数 3 年滚动年化收益 (%)",
            [("3年滚动年化(%)", fund_3y * 100.0, "#1d4ed8", False)],
            unit="%",
            decimals=2,
            mark_lines=[
                {"y": 0, "name": "底部绿灯 0%", "color": "#15803d"},
                {"y": 20, "name": "转守 20%", "color": "#d97706"},
                {"y": 30, "name": "顶部警戒 30%", "color": "#dc2626"},
            ],
        )

    # 3) 居民储蓄存款 / A股总市值
    dep_df = data.get("household_deposit", pd.DataFrame())
    mcap_df = data.get("market_cap_monthly", pd.DataFrame())
    dep_ratio_val = None
    dep_ratio_pct = None
    score_dep = None
    dep_last_month = None
    dep_days_ago = None
    dep_ratio_series = pd.Series(dtype=float)

    if not dep_df.empty and not mcap_df.empty:
        dep_last_month = str(dep_df["month"].iloc[-1])
        dep_days_ago = (date.today() - pd.Timestamp(dep_last_month + "-01").date()).days
        d_s = dep_df.set_index("month")["household_deposit_trillion_cny"].astype(float)
        m_s = mcap_df.set_index("month")["total_cap_trillion"].astype(float)
        all_months = sorted(set(d_s.index) | set(m_s.index))
        aligned = pd.DataFrame(index=all_months)
        aligned["dep"] = d_s.reindex(all_months).ffill()
        aligned["mcap"] = m_s.reindex(all_months).ffill()
        aligned = aligned.dropna()
        if not aligned.empty:
            ratio_m = aligned["dep"] / aligned["mcap"]
            ratio_m.index = pd.to_datetime(ratio_m.index + "-01")
            dep_ratio_series = ratio_m.sort_index()
            dep_ratio_val = float(dep_ratio_series.iloc[-1])
            dep_ratio_pct = float((dep_ratio_series.iloc[-120:] <= dep_ratio_val).mean() * 100.0)
            score_dep = 100.0 - dep_ratio_pct  # 反向：比值越高越冷

    dep_light, dep_label = "neutral", "水位适中"
    if dep_ratio_val is not None:
        if dep_ratio_val >= 2.0:
            dep_light, dep_label = "green", "弹药充沛"
        elif dep_ratio_val <= 1.0:
            dep_light, dep_label = "red", "泡沫警戒"
        elif dep_ratio_val <= 1.3:
            dep_light, dep_label = "yellow", "偏紧转守"
    dep_note = f"住户存款最新月份 {dep_last_month}（距今 {dep_days_ago} 天）" if dep_last_month else "缺少手动存款数据"
    if dep_days_ago is not None and dep_days_ago > int(cfg.get("sla", {}).get("household_deposit_max_days", 65)):
        dep_note += " [请补录最新月份]"
    l1_dep = _light_entry(
        "L1",
        "居民储蓄存款 / A股总市值",
        f"{dep_ratio_val:.2f} (分位 {dep_ratio_pct:.1f}%)" if dep_ratio_val is not None and dep_ratio_pct is not None else "N/A",
        dep_light,
        "≥2.0绿灯 / ≤1.3黄灯转守 / ≤1.0红灯泡沫",
        dep_note,
        status_text=dep_label,
        indicator_id="l1_dep_mcap",
    )
    l1_items.append(l1_dep)
    if not dep_ratio_series.empty:
        series_map["l1_dep_mcap"] = _pack_series(
            "居民储蓄存款 / A股总市值",
            [("存款/总市值", dep_ratio_series, "#1d4ed8", False)],
            unit="倍",
            freq="",
            decimals=2,
            mark_lines=[
                {"y": 2.0, "name": "弹药充沛 2.0", "color": "#15803d"},
                {"y": 1.3, "name": "转守 1.3", "color": "#d97706"},
                {"y": 1.0, "name": "泡沫 1.0", "color": "#dc2626"},
            ],
        )

    # 4) 宽基绝对估值 PE（沪深300参与水温，同时展示上证 & 中证全指）
    pe_300_val = float(pe_hs300.iloc[-1]) if not pe_hs300.empty else None
    pe_300_pct = _pct_rank_latest(pe_hs300, lookback_days) if pe_300_val is not None else None
    pe_sh_val = float(pe_sh.iloc[-1]) if not pe_sh.empty else None
    pe_sh_pct = _pct_rank_latest(pe_sh, lookback_days) if pe_sh_val is not None else None
    pe_all_val = float(pe_zzall.iloc[-1]) if not pe_zzall.empty else None
    pe_all_pct = _pct_rank_latest(pe_zzall, lookback_days) if pe_all_val is not None else None
    score_pe = pe_300_pct  # 正向

    pe_light, pe_label = "neutral", "估值合理"
    if pe_300_pct is not None:
        if pe_300_pct < 20.0:
            pe_light, pe_label = "green", "估值低估"
        elif pe_300_pct > 80.0 or (pe_sh_val is not None and pe_sh_val >= 17.0):
            pe_light, pe_label = "red", "估值高估"
    l1_pe = _light_entry(
        "L1",
        "宽基绝对估值 PE-TTM",
        f"沪深300 {pe_300_val:.2f}({pe_300_pct:.1f}%)" if pe_300_val is not None and pe_300_pct is not None else "N/A",
        pe_light,
        "<20%分位绿灯 / >80%分位或上证PE≥17红灯",
        f"上证 {pe_sh_val:.2f}({pe_sh_pct:.1f}%) | 中证全指 {pe_all_val:.2f}({pe_all_pct:.1f}%)"
        if pe_sh_val and pe_all_val and pe_sh_pct is not None and pe_all_pct is not None
        else "",
        status_text=pe_label,
        indicator_id="l1_pe",
    )
    l1_items.append(l1_pe)
    if not pe_hs300.empty:
        series_map["l1_pe"] = _pack_series(
            "宽基绝对估值 PE-TTM 对比",
            [
                ("沪深300 PE", pe_hs300, "#1d4ed8", False),
                ("上证指数 PE", pe_sh, "#ea580c", False),
                ("中证全指 PE", pe_zzall, "#7c3aed", True),
            ],
            unit="倍",
            decimals=2,
            mark_lines=[{"y": 17.0, "name": "上证高位 17倍", "color": "#dc2626"}],
        )

    # 5) 双口径综合水温（4因子 vs 去ERP 3因子）
    comp_map = {
        "erp": score_erp,
        "fund_3y_cagr": score_f3y,
        "deposit_to_mcap": score_dep,
        "index_pe": score_pe,
    }
    valid_4 = {k: v for k, v in comp_map.items() if v is not None}
    temp_4f = None
    if valid_4:
        w_sum = sum(float(weights_cfg.get(k, 0.25)) for k in valid_4)
        temp_4f = round(sum(v * float(weights_cfg.get(k, 0.25)) for k, v in valid_4.items()) / w_sum, 1)

    valid_3 = {k: v for k, v in valid_4.items() if k != "erp"}
    temp_3f = round(sum(valid_3.values()) / len(valid_3), 1) if valid_3 else None

    # 生成历史月度水温曲线（供看板绘图，2016至今）
    temp_history: list[dict[str, Any]] = []
    if not erp_series.empty and not fund_3y.empty and not pe_hs300.empty:
        m_erp = erp_series.resample("ME").last()
        m_f3y = fund_3y.resample("ME").last()
        m_pe = pe_hs300.resample("ME").last()
        m_dep = dep_ratio_series.resample("ME").last() if not dep_ratio_series.empty else pd.Series(dtype=float)
        hist_df = pd.concat([m_erp.rename("erp"), m_f3y.rename("f3y"), m_pe.rename("pe"), m_dep.rename("dep")], axis=1).sort_index()
        hist_df["dep"] = hist_df["dep"].ffill()
        p_erp = 100.0 - hist_df["erp"].rolling(120, min_periods=24).rank(pct=True) * 100.0
        p_f3y = hist_df["f3y"].rolling(120, min_periods=24).rank(pct=True) * 100.0
        p_pe = hist_df["pe"].rolling(120, min_periods=24).rank(pct=True) * 100.0
        p_dep = 100.0 - hist_df["dep"].rolling(120, min_periods=12).rank(pct=True) * 100.0
        t4_s = pd.concat([p_erp, p_f3y, p_pe, p_dep], axis=1).mean(axis=1)
        t3_s = pd.concat([p_f3y, p_pe, p_dep], axis=1).mean(axis=1)
        for dt in t4_s.dropna().index:
            if dt >= pd.Timestamp("2016-01-01"):
                temp_history.append(
                    {
                        "date": dt.strftime("%Y-%m"),
                        "temp_4f": round(float(t4_s.loc[dt]), 1),
                        "temp_3f": round(float(t3_s.loc[dt]), 1) if pd.notna(t3_s.loc[dt]) else None,
                    }
                )

    # ==================================================================
    # L2：中短期管节奏
    # ==================================================================
    l2_items: list[dict[str, Any]] = []

    # 1) 两融维持担保比例 & 融资交易占比
    margin_df = data.get("margin_account_info", pd.DataFrame())
    if not margin_df.empty:
        col_s = _to_series(margin_df, "collateral_ratio")
        mbuy_s = _to_series(margin_df, "margin_buy")
        if not col_s.empty:
            c_val = float(col_s.iloc[-1])
            peak_1y = float(col_s.iloc[-250:].max())
            dd_1y = (c_val / peak_1y - 1.0) * 100.0
            c_pct3y = _pct_rank_latest(col_s, 750)
            c_light = "green" if (c_val <= 240.0 or (dd_1y < -18.0 and (c_pct3y or 100) < 25.0)) else "neutral"
            l2_items.append(
                _light_entry(
                    "L2",
                    "两融平均维持担保比例",
                    f"{c_val:.1f}% (1年回撤 {dd_1y:.1f}%, 3年分位 {c_pct3y:.1f}%)" if c_pct3y is not None else f"{c_val:.1f}%",
                    c_light,
                    "≤240% 或 峰值回撤>18%且3年分位<25% 绿灯出清",
                    f"数据日期 {col_s.index[-1].strftime('%Y-%m-%d')} (T+1)",
                    status_text="杠杆出清" if c_light == "green" else "杠杆正常",
                    indicator_id="l2_margin_col",
                )
            )
            series_map["l2_margin_col"] = _pack_series(
                "两融平均维持担保比例 (%)",
                [("维持担保比例(%)", col_s, "#1d4ed8", False)],
                unit="%",
                decimals=1,
                mark_lines=[{"y": 240, "name": "去杠杆出清线 240%", "color": "#15803d"}],
            )
        if not mbuy_s.empty and not s_zzall_amt.empty:
            ratio_df = pd.concat([mbuy_s.rename("mbuy"), s_zzall_amt.rename("amt")], axis=1).dropna()
            if not ratio_df.empty:
                r_series = ratio_df["mbuy"] / ratio_df["amt"] * 100.0
                r_val = float(r_series.iloc[-1])
                r_light = "green" if r_val <= 6.0 else ("red" if r_val >= 11.0 else "neutral")
                l2_items.append(
                    _light_entry(
                        "L2",
                        "融资交易占全A成交额比",
                        f"{r_val:.2f}%",
                        r_light,
                        "≤6%偏冷绿灯 / ≥11%偏热红灯",
                        f"数据日期 {ratio_df.index[-1].strftime('%Y-%m-%d')} (T+1)",
                        status_text="情绪偏冷" if r_light == "green" else ("情绪偏热" if r_light == "red" else "情绪温和"),
                        indicator_id="l2_margin_ratio",
                    )
                )
                series_map["l2_margin_ratio"] = _pack_series(
                    "融资交易占全A成交额比例 (%)",
                    [("融资交易占比(%)", r_series, "#1d4ed8", False)],
                    unit="%",
                    decimals=2,
                    mark_lines=[
                        {"y": 6.0, "name": "偏冷 6%", "color": "#15803d"},
                        {"y": 11.0, "name": "偏热 11%", "color": "#dc2626"},
                    ],
                )

    # 2) 全 A 换手率（000985 日成交额 / 当月沪深总市值）
    if not s_zzall_amt.empty and not mcap_df.empty:
        m_cap_latest_100m = float(mcap_df["total_cap_trillion"].iloc[-1]) * 10000.0  # 亿元
        turn_today = float(s_zzall_amt.iloc[-1]) / m_cap_latest_100m * 100.0
        # 构造全历史日频换手率序列
        mcap_s = mcap_df.set_index(pd.to_datetime(mcap_df["month"] + "-01"))["total_cap_trillion"].astype(float) * 10000.0
        mcap_daily = mcap_s.reindex(s_zzall_amt.index, method="ffill").bfill()
        turn_series = (s_zzall_amt / mcap_daily) * 100.0
        # 附 2024-09-23 & 2024-10-08 校准参考
        calib_parts = []
        for cd, cm in [("2024-09-23", "2024-09"), ("2024-10-08", "2024-10")]:
            if pd.Timestamp(cd) in s_zzall_amt.index:
                cap_row = mcap_df[mcap_df["month"] == cm]
                if not cap_row.empty:
                    t_c = float(s_zzall_amt.loc[pd.Timestamp(cd)]) / (float(cap_row["total_cap_trillion"].iloc[0]) * 10000.0) * 100.0
                    calib_parts.append(f"{cd}={t_c:.2f}%")
        t_light = "green" if turn_today <= 0.7 else ("red" if turn_today >= 3.0 else "neutral")
        l2_items.append(
            _light_entry(
                "L2",
                "全A日换手率 (总市值口径)",
                f"{turn_today:.2f}%",
                t_light,
                "≤0.7%地量绿灯 / ≥3.0%狂热红灯",
                "历史校准: " + ", ".join(calib_parts) if calib_parts else "",
                status_text="地量见底" if t_light == "green" else ("狂热放量" if t_light == "red" else "温和换手"),
                indicator_id="l2_turnover",
            )
        )
        series_map["l2_turnover"] = _pack_series(
            "全A日换手率 (总市值口径 %)",
            [("日换手率(%)", turn_series, "#1d4ed8", False)],
            unit="%",
            decimals=2,
            mark_lines=[
                {"y": 0.7, "name": "地量 0.7%", "color": "#15803d"},
                {"y": 3.0, "name": "狂热 3.0%", "color": "#dc2626"},
            ],
        )

    # 3) 右侧确认（MA60 连续 N 日站稳 + 日线 MACD DIF > 0）& 250 日年线
    for idx_code, idx_name, s_idx in [("000001", "上证指数", s_sh), ("000300", "沪深300", s_hs300), ("399006", "创业板指", s_cyb)]:
        if len(s_idx) < 260:
            continue
        ma60 = s_idx.rolling(60).mean()
        ma120 = s_idx.rolling(120).mean()
        ma250 = s_idx.rolling(250).mean()
        above_ma60_streak = bool((s_idx.iloc[-ma60_days:] > ma60.iloc[-ma60_days:]).all())
        above_ma250 = bool(s_idx.iloc[-1] > ma250.iloc[-1])
        macd_d = _calc_macd(s_idx)
        dif_pos = bool(macd_d["dif"].iloc[-1] > 0)
        bias_120 = (float(s_idx.iloc[-1] / ma120.iloc[-1] - 1.0)) * 100.0
        bias_250 = (float(s_idx.iloc[-1] / ma250.iloc[-1] - 1.0)) * 100.0

        right_ok = above_ma60_streak and dif_pos
        if right_ok and above_ma250:
            light, label = "green", "右侧多头"
        elif not above_ma250:
            light, label = "red", "跌破年线"
        else:
            light, label = "neutral", "年线上震荡"
        ind_id = f"l2_trend_{idx_code}"
        l2_items.append(
            _light_entry(
                "L2",
                f"{idx_name} 趋势与右侧确认",
                f"{s_idx.iloc[-1]:.2f} | {'站稳MA60' if above_ma60_streak else 'MA60下'} | {'DIF>0' if dif_pos else 'DIF≤0'} | {'年线上' if above_ma250 else '破年线'}",
                light,
                f"连续{ma60_days}日>MA60且DIF>0确认右侧；跌破250日年线警戒",
                f"120日乖离 {bias_120:+.1f}% | 250日乖离 {bias_250:+.1f}%",
                status_text=label,
                indicator_id=ind_id,
            )
        )
        series_map[ind_id] = _pack_series(
            f"{idx_name} 收盘价 / MA60 / 250日年线",
            [
                ("收盘价", s_idx, "#1d4ed8", False),
                ("60日均线", ma60, "#ea580c", False),
                ("250日年线", ma250, "#dc2626", True),
            ],
            unit="点",
            decimals=1,
        )

    # 4) 上证月线 MACD 死叉（区分月中预警与月末确认）
    if len(s_sh) >= 400:
        sh_m = s_sh.resample("ME").last().dropna()
        macd_m = _calc_macd(sh_m)
        dif_m, dea_m = float(macd_m["dif"].iloc[-1]), float(macd_m["dea"].iloc[-1])
        prev_dif_m, prev_dea_m = float(macd_m["dif"].iloc[-2]), float(macd_m["dea"].iloc[-2])
        is_dead = dif_m < dea_m
        just_crossed = (prev_dif_m >= prev_dea_m) and is_dead
        if is_dead:
            m_light = "red" if is_month_end else "yellow"
            m_label = "月末死叉" if is_month_end else "月中拟死叉"
            m_tag = "月末正式死叉 [最高警戒]" if is_month_end else "月中动态死叉区 [预警待月末确认]"
        else:
            m_light, m_label = "green", "月线多头"
            m_tag = "多头区间 (DIF ≥ DEA)"
        l2_items.append(
            _light_entry(
                "L2",
                "上证月线 MACD",
                f"DIF={dif_m:.1f} / DEA={dea_m:.1f} | {m_tag}",
                m_light,
                "月线MACD死叉为最高级别大周期警戒",
                "本月刚形成死叉" if just_crossed else "",
                status_text=m_label,
                indicator_id="l2_sh_macd_m",
            )
        )
        series_map["l2_sh_macd_m"] = _pack_series(
            "上证指数月线 MACD (DIF / DEA)",
            [
                ("DIF", macd_m["dif"], "#1d4ed8", False),
                ("DEA", macd_m["dea"], "#ea580c", True),
            ],
            unit="",
            freq="",
            decimals=1,
            mark_lines=[{"y": 0, "name": "零轴", "color": "#64748b"}],
        )

    # 5) 中证红利回撤交易尺子 + 股息率 > 4% 前提
    if not s_h00922.empty:
        peak = float(s_h00922.max()) if div_dd_mode == "ath" else float(s_h00922.iloc[-250:].max())
        dd_div = (float(s_h00922.iloc[-1]) / peak - 1.0) * 100.0
        peak_series = s_h00922.cummax() if div_dd_mode == "ath" else s_h00922.rolling(250, min_periods=20).max()
        dd_series = (s_h00922 / peak_series - 1.0) * 100.0
        val_df = data.get("csindex_val_000922", pd.DataFrame())
        dy_val = None
        if not val_df.empty and "dy1" in val_df.columns:
            dy_s = pd.to_numeric(val_df["dy1"], errors="coerce").dropna()
            if not dy_s.empty:
                dy_val = float(dy_s.iloc[-1])
        dy_ok = (dy_val is not None) and (dy_val >= div_min_yield * 100.0)
        if dd_div <= -15.0 and dy_ok:
            dd_light, dd_label = "green", "熊市极值区"
        elif dd_div <= -10.0 and dy_ok:
            dd_light, dd_label = "green", "常规击球区"
        elif dd_div <= -10.0:
            dd_light, dd_label = "yellow", "回撤达标(待看股息)"
        else:
            dd_light, dd_label = "neutral", "正常波动"
        l2_items.append(
            _light_entry(
                "L2",
                "中证红利回撤交易尺子 (H00922)",
                f"回撤 {dd_div:.2f}% | 股息率 {dy_val:.2f}%" if dy_val is not None else f"回撤 {dd_div:.2f}%",
                dd_light,
                "股息率>4%前提下：回撤≥10%常规击球区 / ≥15%熊市极值区",
                f"高点模式={div_dd_mode.upper()} (高点={peak:.1f}) | 股息率前提{'满足' if dy_ok else '未满足/缺失'}",
                status_text=dd_label,
                indicator_id="l2_div_dd",
            )
        )
        series_map["l2_div_dd"] = _pack_series(
            "中证红利全收益 (H00922) 历史回撤 (%)",
            [("相对高点回撤(%)", dd_series, "#1d4ed8", False)],
            unit="%",
            decimals=2,
            mark_lines=[
                {"y": -10.0, "name": "常规击球区 -10%", "color": "#15803d"},
                {"y": -15.0, "name": "熊市极值区 -15%", "color": "#166534"},
            ],
        )

    # ==================================================================
    # L3：风格切换与赛道拥挤度
    # ==================================================================
    l3_items: list[dict[str, Any]] = []

    # 1) 大小盘比值 000300 / 000852（直接展示大盘/小盘风格标签）
    r_size = (s_hs300 / s_zz1000).dropna()
    if not r_size.empty:
        v_sz = float(r_size.iloc[-1])
        p_sz = _pct_rank_latest(r_size, 1250)
        trend_20 = (float(r_size.iloc[-1] / r_size.iloc[-21] - 1.0) * 100.0) if len(r_size) > 21 else 0.0
        if p_sz is not None and p_sz >= 65.0:
            sz_light = "blue"
            sz_label = "大盘风格·短期切小" if trend_20 <= -2.0 else "大盘风格占优"
        elif p_sz is not None and p_sz <= 35.0:
            sz_light = "purple"
            sz_label = "小盘风格·短期切大" if trend_20 >= 2.0 else "小盘风格占优"
        elif trend_20 >= 2.0:
            sz_light, sz_label = "blue", "偏大盘风格"
        elif trend_20 <= -2.0:
            sz_light, sz_label = "purple", "偏小盘风格"
        else:
            sz_light, sz_label = "neutral", "大小盘均衡"
        l3_items.append(
            _light_entry(
                "L3",
                "大小盘风格 (沪深300 / 中证1000)",
                f"{v_sz:.3f} (5年分位 {p_sz:.1f}%, 20日 {trend_20:+.1f}%)" if p_sz is not None else f"{v_sz:.3f}",
                sz_light,
                "比值高位/向上大盘占优，低位/向下小盘占优",
                "结合5年历史位置与20日动量判断当前占优风格",
                status_text=sz_label,
                indicator_id="l3_size_style",
            )
        )
        series_map["l3_size_style"] = _pack_series(
            "大小盘风格比值 (沪深300 / 中证1000，向上大盘强)",
            [("沪深300 / 中证1000", r_size, "#1d4ed8", False)],
            unit="比值",
            decimals=3,
        )

    # 2) 成长 / 价值双比值交叉校验（直接展示成长/价值风格标签）
    r_cyb_300 = (s_cyb / s_hs300).dropna()
    r_cni_gv = (s_cni_g / s_cni_v).dropna()
    if not r_cyb_300.empty and not r_cni_gv.empty:
        p1 = _pct_rank_latest(r_cyb_300, 1250)
        p2 = _pct_rank_latest(r_cni_gv, 1250)
        if p1 is not None and p1 >= 90.0:
            gv_light, gv_label = "red", "成长极热"
        elif p1 is not None and p1 >= 65.0:
            gv_light, gv_label = "blue", "成长风格占优"
        elif p1 is not None and p1 <= 15.0:
            gv_light, gv_label = "green", "价值极致·成长超跌"
        elif (p1 is not None and p1 <= 35.0) or (p1 is not None and p2 is not None and p1 < 45.0 and p2 < 25.0):
            gv_light, gv_label = "purple", "价值风格占优"
        else:
            gv_light, gv_label = "neutral", "成长价值均衡"
        l3_items.append(
            _light_entry(
                "L3",
                "成长/价值双比值交叉校验",
                f"创/300={r_cyb_300.iloc[-1]:.3f}({p1:.1f}%) | 国证成/价={r_cni_gv.iloc[-1]:.3f}({p2:.1f}%)"
                if p1 is not None and p2 is not None
                else "N/A",
                gv_light,
                "双比值并看：高位成长占优/过热，低位价值占优",
                "防范国证成长受旧成长白酒/医药权重拖累失真",
                status_text=gv_label,
                indicator_id="l3_gv_style",
            )
        )
        series_map["l3_gv_style"] = _pack_series(
            "成长 / 价值双比值走势（向上成长强、向下价值强）",
            [
                ("创业板指 / 沪深300", r_cyb_300, "#1d4ed8", False),
                ("国证成长 / 国证价值", r_cni_gv, "#7c3aed", True),
            ],
            unit="比值",
            decimals=3,
        )

    # 3) 申万 31 一级行业成交额占比（拥挤度）
    sw_df = data.get("sw_l1_amounts", pd.DataFrame())
    sw_top10: list[dict[str, Any]] = []
    if not sw_df.empty and len(sw_df.columns) > 5:
        latest_row = sw_df.iloc[-1]
        sw_date = str(latest_row["date"])
        vals = pd.to_numeric(latest_row.drop("date"), errors="coerce").dropna()
        total_amt = float(vals.sum())
        if total_amt > 0:
            shares = (vals / total_amt * 100.0).sort_values(ascending=False)
            sw_top10 = [{"name": k, "pct": round(float(v), 2)} for k, v in shares.head(10).items()]

            div_five = l3_cfg.get("dividend_core_five", ["银行", "煤炭", "石油石化", "公用事业", "交通运输"])
            tmt_four = l3_cfg.get("tmt_four", ["电子", "通信", "计算机", "传媒"])
            div5_pct = float(shares.reindex(div_five).fillna(0.0).sum())
            ele_pct = float(shares.get("电子", 0.0))
            ele_com_pct = float(shares.get("电子", 0.0) + shares.get("通信", 0.0))
            tmt_pct = float(shares.reindex(tmt_four).fillna(0.0).sum())

            # 历史占比序列（用于弹窗走势图）
            sw_num = sw_df.set_index(pd.to_datetime(sw_df["date"])).apply(pd.to_numeric, errors="coerce")
            sw_tot = sw_num.sum(axis=1).replace(0.0, np.nan)
            sw_pct_df = sw_num.div(sw_tot, axis=0) * 100.0
            div5_hist = sw_pct_df[[c for c in div_five if c in sw_pct_df.columns]].sum(axis=1)
            ele_hist = sw_pct_df["电子"] if "电子" in sw_pct_df.columns else pd.Series(dtype=float)
            ele_com_hist = sw_pct_df[[c for c in ("电子", "通信") if c in sw_pct_df.columns]].sum(axis=1)
            tmt_hist = sw_pct_df[[c for c in tmt_four if c in sw_pct_df.columns]].sum(axis=1)

            d5_light = "green" if div5_pct <= 5.0 else ("red" if div5_pct >= 10.0 else "neutral")
            l3_items.append(
                _light_entry(
                    "L3",
                    "红利核心五行业成交占比",
                    f"{div5_pct:.2f}%",
                    d5_light,
                    "≤5%冷门底绿灯 / 10%~13%拥挤警戒红灯",
                    f"{'/'.join(div_five)} (截至 {sw_date})",
                    status_text="红利冷门" if d5_light == "green" else ("红利拥挤" if d5_light == "red" else "热度适中"),
                    indicator_id="l3_div5_crowd",
                )
            )
            series_map["l3_div5_crowd"] = _pack_series(
                "红利核心五行业成交额占比 (%)",
                [("红利五行业占比(%)", div5_hist, "#1d4ed8", False)],
                unit="%",
                decimals=2,
                mark_lines=[
                    {"y": 5.0, "name": "冷门底 5%", "color": "#15803d"},
                    {"y": 10.0, "name": "拥挤警戒 10%", "color": "#dc2626"},
                ],
            )
            tmt_light = "red" if (ele_pct >= 25.0 or ele_com_pct >= 40.0) else "neutral"
            l3_items.append(
                _light_entry(
                    "L3",
                    "科技(电子/通信/TMT)虹吸拥挤度",
                    f"电子 {ele_pct:.1f}% | 电子+通信 {ele_com_pct:.1f}% | TMT合计 {tmt_pct:.1f}%",
                    tmt_light,
                    "电子≥25~28% 或 电子+通信≥40% 虹吸警戒",
                    f"截至 {sw_date}",
                    status_text="科技虹吸" if tmt_light == "red" else "热度适中",
                    indicator_id="l3_tmt_crowd",
                )
            )
            series_map["l3_tmt_crowd"] = _pack_series(
                "科技赛道成交额占比 (%)",
                [
                    ("电子(%)", ele_hist, "#1d4ed8", False),
                    ("电子+通信(%)", ele_com_hist, "#ea580c", False),
                    ("TMT四行业合计(%)", tmt_hist, "#7c3aed", True),
                ],
                unit="%",
                decimals=2,
                mark_lines=[
                    {"y": 25.0, "name": "电子警戒 25%", "color": "#d97706"},
                    {"y": 40.0, "name": "电子+通信 40%", "color": "#dc2626"},
                ],
            )

    # ==================================================================
    # 跨资产与情绪辅助
    # ==================================================================
    cross_items: list[dict[str, Any]] = []

    # 1) 10 年期美债收益率 + 2 年 Z-score
    if len(us10y) >= 200:
        u_val = float(us10y.iloc[-1])
        win = us10y.iloc[-500:]
        z = float((u_val - win.mean()) / win.std(ddof=1)) if win.std(ddof=1) > 0 else 0.0
        u_light = "red" if z > 1.0 else ("green" if z < -1.0 else "neutral")
        cross_items.append(
            _light_entry(
                "Cross",
                "10年期美债收益率",
                f"{u_val:.2f}% (2年Z={z:+.2f})",
                u_light,
                "Z>+1警戒红灯 / Z<-1机遇绿灯",
                f"数据日期 {us10y.index[-1].strftime('%Y-%m-%d')} (T+1)",
                status_text="利率警戒" if u_light == "red" else ("利率宽松" if u_light == "green" else "利率温和"),
                indicator_id="cross_us10y",
            )
        )
        series_map["cross_us10y"] = _pack_series(
            "10年期美债收益率 (%)",
            [("10Y美债收益率(%)", us10y, "#dc2626", False)],
            unit="%",
            decimals=2,
        )

    # 2) 恒生科技 HSTECH（年线乖离 + 14日 RSI）
    s_hstech = _to_series(data.get("HSTECH"), "close")
    if len(s_hstech) >= 260:
        h_val = float(s_hstech.iloc[-1])
        h_ma250_s = s_hstech.rolling(250).mean()
        h_ma250 = float(h_ma250_s.iloc[-1])
        h_bias = (h_val / h_ma250 - 1.0) * 100.0
        h_rsi = float(_calc_rsi(s_hstech, 14).iloc[-1])
        h_light = "red" if h_rsi >= 70.0 else ("green" if h_rsi <= 30.0 else "neutral")
        cross_items.append(
            _light_entry(
                "Cross",
                "恒生科技指数 (HSTECH)",
                f"{h_val:.1f} | 年线乖离 {h_bias:+.1f}% | RSI14={h_rsi:.1f}",
                h_light,
                "RSI>70超买红灯 / RSI<30超卖绿灯",
                f"数据日期 {s_hstech.index[-1].strftime('%Y-%m-%d')} (HK)",
                status_text="超买警戒" if h_light == "red" else ("超卖机会" if h_light == "green" else "区间震荡"),
                indicator_id="cross_hstech",
            )
        )
        series_map["cross_hstech"] = _pack_series(
            "恒生科技指数 (HSTECH) 与 250 日年线",
            [
                ("恒生科技", s_hstech, "#1d4ed8", False),
                ("250日年线", h_ma250_s, "#dc2626", True),
            ],
            unit="点",
            start="2020-08-01",
            decimals=1,
        )

    # 3) 国内金银比：(Au99.99 × 1000) / Ag(T+D)
    s_au = _to_series(data.get("Au99.99"), "close")
    s_ag = _to_series(data.get("Ag(T+D)"), "close")
    gs_df = pd.concat([s_au.rename("au"), s_ag.rename("ag")], axis=1).dropna()
    if not gs_df.empty:
        gs_ratio = (gs_df["au"] * 1000.0) / gs_df["ag"]
        gs_val = float(gs_ratio.iloc[-1])
        gs_pct = _pct_rank_latest(gs_ratio, 1250)
        if gs_pct is not None and gs_pct >= 85.0:
            gs_light, gs_label = "green", "金高银低"
        elif gs_pct is not None and gs_pct <= 15.0:
            gs_light, gs_label = "yellow", "金低银高"
        else:
            gs_light, gs_label = "neutral", "比值均衡"
        cross_items.append(
            _light_entry(
                "Cross",
                "国内金银比 (Au×1000 / Ag)",
                f"{gs_val:.1f} (5年分位 {gs_pct:.1f}%)" if gs_pct is not None else f"{gs_val:.1f}",
                gs_light,
                "极高分位提示白银相对低估 / 极低分位提示白银偏热",
                f"Au99.99={gs_df['au'].iloc[-1]:.2f}元/克 | Ag(T+D)={gs_df['ag'].iloc[-1]:.0f}元/千克",
                status_text=gs_label,
                indicator_id="cross_gold_silver",
            )
        )
        series_map["cross_gold_silver"] = _pack_series(
            "国内金银比 (Au99.99 × 1000 / Ag(T+D))",
            [("国内金银比", gs_ratio, "#d97706", False)],
            unit="倍",
            start="2016-12-01",
            decimals=1,
        )

    # 汇总所有触发红绿灯的条目
    for item in l1_items + l2_items + l3_items + cross_items:
        if item["light"] in ("red", "yellow", "green"):
            alerts.append(item)

    return {
        "temperature": {
            "temp_4f": temp_4f,
            "temp_3f_ex_erp": temp_3f,
            "zone": "低估进攻" if (temp_4f is not None and temp_4f < 30) else ("高估防守" if (temp_4f is not None and temp_4f > 70) else "均衡震荡"),
            "components": {k: (round(v, 1) if v is not None else None) for k, v in comp_map.items()},
            "deposit_last_month": dep_last_month,
            "deposit_days_ago": dep_days_ago,
            "history": temp_history,
        },
        "l1": l1_items,
        "l2": l2_items,
        "l3": l3_items,
        "cross_asset": cross_items,
        "sw_top10": sw_top10,
        "alerts": alerts,
        "series": series_map,
    }
