"""
阶段零（第三轮）：绕开东方财富 push2 限流，验证非 push2 高可靠数据源：
1. CSIndex 官网 API 的 peg(PE) 字段历史覆盖度（H00922 / 000922 / 000985 / 000300 / 000852 / 000001）
2. 新浪 / 腾讯 / 国证官网 API 获取深市及港股指数（399606, 399006, 399370, 399371, HSTECH）
3. 住户存款宏观接口（macro_china_rmb_deposit_ths / macro_china_deposit）
4. stock_a_ttm_lyr / stock_a_gxl_lg
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import akshare as ak
import pandas as pd
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def run_probe(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        info = fn()
        elapsed = round(time.perf_counter() - t0, 2)
        res = {"name": name, "status": "OK", "elapsed_s": elapsed, **info}
        print(f"[OK]   {name} ({elapsed}s) -> {info.get('summary', '')}")
        return res
    except Exception as e:
        elapsed = round(time.perf_counter() - t0, 2)
        err = f"{type(e).__name__}: {e}"
        res = {"name": name, "status": "FAIL", "elapsed_s": elapsed, "error": err}
        print(f"[FAIL] {name} ({elapsed}s) -> {err}")
        return res


def _df_summary(df: pd.DataFrame, date_col: str | None = None) -> dict[str, Any]:
    cols = list(df.columns)
    if date_col is None:
        for c in cols:
            if any(k in str(c).lower() for k in ("date", "日期", "时间", "月份", "trade_date", "tradedate")):
                date_col = c
                break
    min_d = max_d = None
    if date_col and date_col in df.columns and len(df) > 0:
        s = df[date_col].astype(str)
        min_d, max_d = s.iloc[0], s.iloc[-1]
        if min_d > max_d:
            min_d, max_d = max_d, min_d
    return {
        "rows": len(df),
        "cols": cols[:10],
        "min_date": min_d,
        "max_date": max_d,
        "summary": f"rows={len(df)}, range={min_d}..{max_d}, cols={cols[:6]}",
    }


def fetch_csindex_pe_check(code: str) -> dict[str, Any]:
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": "20100101", "endDate": "20261231"}
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.csindex.com.cn/"}
    r = requests.get(url, params=params, headers=headers, timeout=15)
    r.raise_for_status()
    df = pd.DataFrame(r.json().get("data") or [])
    if len(df) == 0:
        return {"rows": 0, "summary": "EMPTY"}
    peg_non_null = df["peg"].notna().sum() if "peg" in df.columns else 0
    peg_min_d = df.loc[df["peg"].notna(), "tradeDate"].min() if peg_non_null > 0 else None
    peg_max_d = df.loc[df["peg"].notna(), "tradeDate"].max() if peg_non_null > 0 else None
    latest_peg = df.loc[df["peg"].notna(), "peg"].iloc[-1] if peg_non_null > 0 else None
    return {
        **_df_summary(df, "tradeDate"),
        "peg_non_null": int(peg_non_null),
        "peg_range": f"{peg_min_d}..{peg_max_d}",
        "latest_peg": latest_peg,
        "summary": f"rows={len(df)} ({df['tradeDate'].min()}..{df['tradeDate'].max()}), peg_non_null={peg_non_null} ({peg_min_d}..{peg_max_d}), latest_peg={latest_peg}",
    }


def main() -> None:
    print(f"=== Round 3 PoC (Non-Push2) | AkShare {ak.__version__} ===\n")
    results: list[dict[str, Any]] = []

    # 1. CSIndex 官网全量日线 + PE(peg) 历史覆盖检查
    for code, label in [
        ("H00922", "中证红利全收益"),
        ("000922", "中证红利"),
        ("000985", "中证全指"),
        ("000300", "沪深300"),
        ("000852", "中证1000"),
        ("000001", "上证指数"),
    ]:
        results.append(run_probe(f"1. CSIndex {code} {label}", lambda c=code: fetch_csindex_pe_check(c)))

    # 2. 查找非 push2 指数日线接口名（新浪/腾讯/港股）
    def probe_index_apis() -> dict[str, Any]:
        cands = [n for n in dir(ak) if ("index" in n and ("daily" in n or "hist" in n or "tx" in n or "sina" in n or "hk" in n))]
        return {"apis": cands, "summary": f"count={len(cands)}: {cands[:12]}"}

    results.append(run_probe("2a. 非push2指数接口清单", probe_index_apis))

    # 测新浪/腾讯获取 399606 / 399006 / 399370 / 399371 / HSTECH
    for api_name, sym, label in [
        ("index_zh_daily_sina", "sz399606", "创业板R(新浪)"),
        ("index_zh_daily_sina", "sz399006", "创业板指(新浪)"),
        ("index_zh_daily_tx", "sz399606", "创业板R(腾讯)"),
        ("index_zh_daily_tx", "sz399006", "创业板指(腾讯)"),
        ("index_zh_daily_tx", "sz399370", "国证成长(腾讯)"),
        ("index_zh_daily_tx", "sz399371", "国证价值(腾讯)"),
        ("index_hk_daily_sina", "HSTECH", "恒生科技(新浪)"),
    ]:
        if hasattr(ak, api_name):
            fn = getattr(ak, api_name)
            results.append(run_probe(f"2. {label} {api_name}({sym})", lambda f=fn, s=sym: _df_summary(f(symbol=s))))
        else:
            results.append(run_probe(f"2. {label} {api_name}({sym})", lambda a=api_name: (_ for _ in ()).throw(AttributeError(f"No {a}"))))

    # 3. 住户存款 & 全A PE / 股息率
    for api_name, label in [
        ("macro_china_rmb_deposit_ths", "人民币存款(同花顺)"),
        ("macro_china_deposit", "存款(宏观)"),
        ("stock_a_ttm_lyr", "全A PE TTM/LYR"),
        ("stock_a_gxl_lg", "A股股息率(乐咕)"),
    ]:
        if hasattr(ak, api_name):
            fn = getattr(ak, api_name)
            results.append(run_probe(f"3. {label} ({api_name})", lambda f=fn: _df_summary(f())))

    out_path = Path(__file__).resolve().parent.parent / "data" / "poc_results_r3.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    ok_cnt = sum(1 for r in results if r["status"] == "OK")
    print(f"\n=== Round 3 PoC 完成: {ok_cnt}/{len(results)} 成功，已保存至 {out_path} ===")


if __name__ == "__main__":
    main()
