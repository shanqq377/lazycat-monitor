"""
统一数据采集与增量缓存层（完全去东方财富 push2 化）。

主数据源（阶段零 PoC 已全部实测通过）：
- 中证官网 API (csindex-home/perf/index-perf)：H00922 / 000922 / H00300 / 000300 / H00905 / 000985 / 000852 / 000001 / 930950（含日频 PE 字段 peg 与成交额 tradingValue）
- 新浪 / 腾讯 (ak.index_zh_daily_sina / ak.index_zh_daily_tx)：sz399606 创业板R / sz399006 / sz399370 / sz399371
- 东方财富开放式基金累计净值 (ak.fund_open_fund_info_em)：161119 / 460300 / 160119 / 000216
- 中债新综合财富指数 (ak.bond_new_composite_index_cbond)
- 中美国债收益率 (ak.bond_zh_us_yield_em)
- 两融数据 (ak.stock_margin_account_info)
- 上金所现货 (ak.spot_hist_sge)
- 恒生科技 (ak.index_hk_daily_sina)
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, asdict
from datetime import date
from pathlib import Path
from typing import Callable, TypeVar

import akshare as ak
import pandas as pd
import requests

logger = logging.getLogger(__name__)

T = TypeVar("T")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


DATA_LABELS: dict[str, str] = {
    "trade_calendar": "A股交易日历（新浪）",
    "csindex_000001": "上证指数 · 日线与PE（L1/L2）",
    "csindex_000300": "沪深300 · 日线与PE（L1/L2/L3）",
    "csindex_000852": "中证1000 · 日线（L3大小盘）",
    "csindex_000985": "中证全指 · 日线/PE/全A成交额（L1/L2）",
    "csindex_000922": "中证红利 · 日线与PE（红利N5）",
    "csindex_H00922": "中证红利全收益 · 日线（创/红、红利N5/V2、L2回撤）",
    "csindex_H00300": "沪深300全收益 · 日线（MARP指数参考）",
    "csindex_H00905": "中证500全收益 · 日线（MARP指数参考）",
    "csindex_930950": "中证偏股基金指数 · 日线（L1三年滚动年化）",
    "sz_sz399606": "创业板R全收益 · 日线（创/红WB、创/红GPT）",
    "sz_sz399006": "创业板指 · 日线（L2趋势、L3成长/价值）",
    "sz_sz399370": "国证成长 · 日线（L3成长/价值）",
    "sz_sz399371": "国证价值 · 日线（L3成长/价值）",
    "cbond_new_composite_wealth": "中债新综合财富指数 · 日线（红利N5/V2配债）",
    "bond_zh_us_yield": "中美国债收益率 · 10Y中债与10Y美债（L1/跨资产）",
    "csindex_val_000922": "中证红利估值 · 最新股息率（L2红利击球前提）",
    "margin_account_info": "两融汇总 · 平均维持担保比例与融资买入额（L2）",
    "market_cap_monthly": "沪深A股月度总市值（L1存款/总市值、L2换手率）",
    "household_deposit": "居民储蓄存款 · 手动月度表（L1存款/总市值）",
    "hk_HSTECH": "恒生科技指数 · 日线（跨资产年线乖离与RSI）",
    "sge_Au99_99": "上海金现货 Au99.99（跨资产国内金银比）",
    "sge_Ag_TpD": "上海银现货 Ag(T+D)（跨资产国内金银比）",
    "sw_l1_amounts": "申万31个一级行业日成交额（L3行业拥挤度）",
    "fund_460300": "华泰柏瑞沪深300联接A · 累计净值（MARP策略）",
    "fund_160119": "南方中证500联接A · 累计净值（MARP策略）",
    "fund_161119": "易方达中债新综指LOF A · 累计净值（MARP策略）",
    "fund_000216": "华安黄金联接A · 累计净值（MARP策略）",
}


@dataclass
class DataHealth:
    key: str
    label: str
    source: str
    sla: str  # T+0 / T+1 / HK / M
    status: str  # OK / LAGGING / FAILED
    rows: int
    last_date: str | None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _retry(fn: Callable[[], T], attempts: int = 3, base_delay: float = 3.0) -> T:
    last_err: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if i < attempts - 1:
                time.sleep(base_delay * (2**i))
    assert last_err is not None
    raise last_err


def _save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def _load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def _merge_incremental(old_df: pd.DataFrame | None, new_df: pd.DataFrame, key: str = "date") -> pd.DataFrame:
    if old_df is None or old_df.empty:
        out = new_df.copy()
    else:
        out = pd.concat([old_df, new_df], ignore_index=True)
    out = out.drop_duplicates(subset=[key], keep="last").sort_values(key).reset_index(drop=True)
    return out


class DataFetcher:
    """带本地 CSV 缓存、多源回退与分级健康度记录的数据采集器。"""

    def __init__(self, cache_dir: Path = CACHE_DIR, force_refresh: bool = False) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.force_refresh = force_refresh
        self.health: dict[str, DataHealth] = {}
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://www.csindex.com.cn/",
            }
        )

    def _record(
        self,
        key: str,
        source: str,
        sla: str,
        df: pd.DataFrame | None,
        status: str = "OK",
        error: str | None = None,
    ) -> None:
        last_date = None
        rows = 0
        if df is not None and not df.empty:
            rows = len(df)
            if "date" in df.columns:
                last_date = str(df["date"].iloc[-1])
        self.health[key] = DataHealth(
            key=key,
            label=DATA_LABELS.get(key, key),
            source=source,
            sla=sla,
            status=status,
            rows=rows,
            last_date=last_date,
            error=error,
        )

    # ------------------------------------------------------------------
    # 0. 交易日历
    # ------------------------------------------------------------------
    def get_trade_calendar(self) -> pd.DataFrame:
        path = self.cache_dir / "trade_calendar.csv"
        cached = _load_csv(path)
        today_str = date.today().isoformat()
        if cached is not None and not cached.empty and str(cached["date"].iloc[-1]) >= today_str:
            self._record("trade_calendar", "cache", "T+0", cached)
            return cached
        df = _retry(lambda: ak.calendar_trade_date_hist_sina())
        df = pd.DataFrame({"date": pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")})
        df = df.drop_duplicates().sort_values("date").reset_index(drop=True)
        _save_csv(df, path)
        self._record("trade_calendar", "calendar_trade_date_hist_sina", "T+0", df)
        return df

    # ------------------------------------------------------------------
    # 1. 中证指数官网 API（含日线收盘价、成交额、日频 PE peg）
    # ------------------------------------------------------------------
    def _fetch_csindex_raw(self, code: str, start_date: str = "20100101", end_date: str = "20261231") -> pd.DataFrame:
        url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
        params = {"indexCode": code, "startDate": start_date, "endDate": end_date}

        def _do() -> pd.DataFrame:
            resp = self.session.get(url, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json().get("data") or []
            if not data:
                raise ValueError(f"CSIndex 返回空数据: {code}")
            raw = pd.DataFrame(data)
            out = pd.DataFrame(
                {
                    "date": pd.to_datetime(raw["tradeDate"].astype(str), format="%Y%m%d").dt.strftime("%Y-%m-%d"),
                    "open": pd.to_numeric(raw.get("open"), errors="coerce"),
                    "high": pd.to_numeric(raw.get("high"), errors="coerce"),
                    "low": pd.to_numeric(raw.get("low"), errors="coerce"),
                    "close": pd.to_numeric(raw["close"], errors="coerce"),
                    "volume": pd.to_numeric(raw.get("tradingVol"), errors="coerce"),
                    "amount": pd.to_numeric(raw.get("tradingValue"), errors="coerce"),
                    "pe": pd.to_numeric(raw.get("peg"), errors="coerce"),
                }
            )
            return out.dropna(subset=["close"]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

        return _retry(_do)

    def get_csindex(self, code: str, start_date: str = "20100101", end_date: str = "20261231", sla: str = "T+0") -> pd.DataFrame:
        key = f"csindex_{code}"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", sla, cached)
            return cached
        try:
            if cached is not None and not cached.empty and not self.force_refresh:
                inc_start = (pd.Timestamp(cached["date"].iloc[-1]) - pd.Timedelta(days=10)).strftime("%Y%m%d")
                new_df = self._fetch_csindex_raw(code, start_date=inc_start, end_date=end_date)
                df = _merge_incremental(cached, new_df)
            else:
                df = self._fetch_csindex_raw(code, start_date=start_date, end_date=end_date)
            _save_csv(df, path)
            self._record(key, f"csindex:{code}", sla, df)
            return df
        except Exception as e:
            if cached is not None:
                self._record(key, "cache_fallback", sla, cached, status="LAGGING", error=str(e))
                return cached
            self._record(key, f"csindex:{code}", sla, None, status="FAILED", error=str(e))
            raise

    # ------------------------------------------------------------------
    # 2. 深市指数（新浪主源 -> 腾讯 Fallback）
    # ------------------------------------------------------------------
    def get_sz_index(self, symbol: str) -> pd.DataFrame:
        """symbol 例如 sz399606 / sz399006 / sz399370 / sz399371"""
        key = f"sz_{symbol}"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "T+0", cached)
            return cached

        def _norm(raw: pd.DataFrame) -> pd.DataFrame:
            out = pd.DataFrame(
                {
                    "date": pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d"),
                    "open": pd.to_numeric(raw["open"], errors="coerce"),
                    "high": pd.to_numeric(raw["high"], errors="coerce"),
                    "low": pd.to_numeric(raw["low"], errors="coerce"),
                    "close": pd.to_numeric(raw["close"], errors="coerce"),
                    "volume": pd.to_numeric(raw["volume"], errors="coerce"),
                }
            )
            return out.dropna(subset=["close"]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

        errors: list[str] = []
        for src_name, fn in [
            ("sina", lambda: ak.index_zh_daily_sina(symbol=symbol)),
            ("tx", lambda: ak.index_zh_daily_tx(symbol=symbol)),
        ]:
            try:
                raw = _retry(fn, attempts=2, base_delay=2.0)
                df = _norm(raw)
                _save_csv(df, path)
                self._record(key, f"{src_name}:{symbol}", "T+0", df)
                return df
            except Exception as e:
                errors.append(f"{src_name}: {e}")

        if cached is not None:
            self._record(key, "cache_fallback", "T+0", cached, status="LAGGING", error="; ".join(errors))
            return cached
        err_msg = "; ".join(errors)
        self._record(key, f"sz:{symbol}", "T+0", None, status="FAILED", error=err_msg)
        raise RuntimeError(f"无法获取 {symbol}: {err_msg}")

    # ------------------------------------------------------------------
    # 3. 债券指数（中债新综合财富指数）
    # ------------------------------------------------------------------
    def get_bond_composite_index(self) -> pd.DataFrame:
        key = "cbond_new_composite_wealth"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "T+0", cached)
            return cached
        raw = _retry(lambda: ak.bond_new_composite_index_cbond(indicator="财富", period="总值"))
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d"),
                "close": pd.to_numeric(raw["value"], errors="coerce"),
            }
        ).dropna().drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        _save_csv(df, path)
        self._record(key, "bond_new_composite_index_cbond", "T+0", df)
        return df

    # ------------------------------------------------------------------
    # 4. 开放式基金累计净值走势（MARP 原文 4 只代表基金）
    # ------------------------------------------------------------------
    def get_fund_nav(self, code: str) -> pd.DataFrame:
        key = f"fund_{code}"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "T+1", cached)
            return cached
        raw = _retry(lambda: ak.fund_open_fund_info_em(symbol=code, indicator="累计净值走势"))
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw["净值日期"]).dt.strftime("%Y-%m-%d"),
                "close": pd.to_numeric(raw["累计净值"], errors="coerce"),
            }
        ).dropna().drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        _save_csv(df, path)
        self._record(key, f"fund_em:{code}", "T+1", df)
        return df

    # ------------------------------------------------------------------
    # 5. 中美国债收益率
    # ------------------------------------------------------------------
    def get_bond_yields(self, start_date: str = "20100101") -> pd.DataFrame:
        key = "bond_zh_us_yield"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "T+1", cached)
            return cached
        raw = _retry(lambda: ak.bond_zh_us_yield_em(start_date=start_date))
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw["日期"]).dt.strftime("%Y-%m-%d"),
                "cn_10y": pd.to_numeric(raw["中国国债收益率10年"], errors="coerce"),
                "cn_2y": pd.to_numeric(raw["中国国债收益率2年"], errors="coerce"),
                "us_10y": pd.to_numeric(raw["美国国债收益率10年"], errors="coerce"),
                "us_2y": pd.to_numeric(raw["美国国债收益率2年"], errors="coerce"),
            }
        ).dropna(subset=["cn_10y"], how="all").drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        _save_csv(df, path)
        self._record(key, "bond_zh_us_yield_em", "T+1", df)
        return df

    # ------------------------------------------------------------------
    # 6. 上金所现货（Au99.99 / Ag(T+D)）
    # ------------------------------------------------------------------
    def get_sge_spot(self, symbol: str = "Au99.99") -> pd.DataFrame:
        safe = symbol.replace("(", "_").replace(")", "").replace("+", "p").replace(".", "_")
        key = f"sge_{safe}"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "T+0", cached)
            return cached
        raw = _retry(lambda: ak.spot_hist_sge(symbol=symbol))
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d"),
                "open": pd.to_numeric(raw["open"], errors="coerce"),
                "high": pd.to_numeric(raw["high"], errors="coerce"),
                "low": pd.to_numeric(raw["low"], errors="coerce"),
                "close": pd.to_numeric(raw["close"], errors="coerce"),
            }
        ).dropna(subset=["close"]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        _save_csv(df, path)
        self._record(key, f"sge:{symbol}", "T+0", df)
        return df

    # ------------------------------------------------------------------
    # 7. 中证官网估值（含近 20 日股息率，用于中证红利股息率 > 4% 校验）
    # ------------------------------------------------------------------
    def get_csindex_valuation(self, code: str = "000922") -> pd.DataFrame:
        key = f"csindex_val_{code}"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "T+1", cached)
            return cached
        try:
            raw = _retry(lambda: ak.index_value_csindex(symbol=code))
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(raw["日期"]).dt.strftime("%Y-%m-%d"),
                    "pe1": pd.to_numeric(raw.get("市盈率1"), errors="coerce"),
                    "pe2": pd.to_numeric(raw.get("市盈率2"), errors="coerce"),
                    "dy1": pd.to_numeric(raw.get("股息率1"), errors="coerce"),
                    "dy2": pd.to_numeric(raw.get("股息率2"), errors="coerce"),
                }
            ).dropna(subset=["date"])
            df = _merge_incremental(cached, df)
            _save_csv(df, path)
            self._record(key, f"index_value_csindex:{code}", "T+1", df)
            return df
        except Exception as e:
            if cached is not None:
                self._record(key, "cache_fallback", "T+1", cached, status="LAGGING", error=str(e))
                return cached
            self._record(key, f"index_value_csindex:{code}", "T+1", None, status="FAILED", error=str(e))
            raise

    # ------------------------------------------------------------------
    # 8. 两融数据（平均维持担保比例 & 融资买入额，T+1 SLA）
    # ------------------------------------------------------------------
    def get_margin_info(self) -> pd.DataFrame:
        key = "margin_account_info"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "T+1", cached)
            return cached
        try:
            raw = _retry(lambda: ak.stock_margin_account_info())
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(raw["日期"]).dt.strftime("%Y-%m-%d"),
                    "margin_balance": pd.to_numeric(raw.get("融资余额"), errors="coerce"),
                    "margin_buy": pd.to_numeric(raw.get("融资买入额"), errors="coerce"),
                    "collateral_ratio": pd.to_numeric(raw.get("平均维持担保比例"), errors="coerce"),
                }
            ).dropna(subset=["date"]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            _save_csv(df, path)
            self._record(key, "stock_margin_account_info", "T+1", df)
            return df
        except Exception as e:
            if cached is not None:
                self._record(key, "cache_fallback", "T+1", cached, status="LAGGING", error=str(e))
                return cached
            self._record(key, "stock_margin_account_info", "T+1", None, status="FAILED", error=str(e))
            raise

    # ------------------------------------------------------------------
    # 9. 沪深 A 股月度总市值（用于 L1 居民储蓄存款 / A股总市值）
    # ------------------------------------------------------------------
    def get_market_cap_monthly(self) -> pd.DataFrame:
        key = "market_cap_monthly"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "M", cached)
            return cached
        try:
            raw = _retry(lambda: ak.macro_china_stock_market_cap())
            # 数据日期格式如 "2026年12月份"
            dt_str = (
                raw["数据日期"]
                .astype(str)
                .str.replace("年", "-", regex=False)
                .str.replace("月份", "-01", regex=False)
                .str.replace("月", "-01", regex=False)
            )
            dt = pd.to_datetime(dt_str, errors="coerce")
            sh_cap = pd.to_numeric(raw.get("市价总值-上海"), errors="coerce")
            sz_cap = pd.to_numeric(raw.get("市价总值-深圳"), errors="coerce")
            # 单位：亿元 -> 合计转万亿元
            total_trillion = (sh_cap.fillna(0.0) + sz_cap.fillna(0.0)) / 10000.0
            df = pd.DataFrame(
                {
                    "date": dt.dt.strftime("%Y-%m-%d"),
                    "month": dt.dt.strftime("%Y-%m"),
                    "sh_cap_100m": sh_cap,
                    "sz_cap_100m": sz_cap,
                    "total_cap_trillion": total_trillion.round(4),
                }
            ).dropna(subset=["date"])
            df = df[df["total_cap_trillion"] > 0].drop_duplicates(subset=["month"]).sort_values("month").reset_index(drop=True)
            _save_csv(df, path)
            self._record(key, "macro_china_stock_market_cap", "M", df)
            return df
        except Exception as e:
            if cached is not None:
                self._record(key, "cache_fallback", "M", cached, status="LAGGING", error=str(e))
                return cached
            self._record(key, "macro_china_stock_market_cap", "M", None, status="FAILED", error=str(e))
            raise

    # ------------------------------------------------------------------
    # 10. 恒生科技指数（新浪源，HK 独立日历 SLA）
    # ------------------------------------------------------------------
    def get_hk_index(self, symbol: str = "HSTECH") -> pd.DataFrame:
        key = f"hk_{symbol}"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "HK", cached)
            return cached
        try:
            raw = _retry(lambda: ak.index_hk_daily_sina(symbol=symbol))
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d"),
                    "open": pd.to_numeric(raw["open"], errors="coerce"),
                    "high": pd.to_numeric(raw["high"], errors="coerce"),
                    "low": pd.to_numeric(raw["low"], errors="coerce"),
                    "close": pd.to_numeric(raw["close"], errors="coerce"),
                    "volume": pd.to_numeric(raw["volume"], errors="coerce"),
                }
            ).dropna(subset=["close"]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            _save_csv(df, path)
            self._record(key, f"index_hk_daily_sina:{symbol}", "HK", df)
            return df
        except Exception as e:
            if cached is not None:
                self._record(key, "cache_fallback", "HK", cached, status="LAGGING", error=str(e))
                return cached
            self._record(key, f"index_hk_daily_sina:{symbol}", "HK", None, status="FAILED", error=str(e))
            raise

    # ------------------------------------------------------------------
    # 11. 申万 31 个一级行业成交额（增量缓存 + 随机延时防限流）
    # ------------------------------------------------------------------
    def get_sw_industry_amounts(self) -> pd.DataFrame:
        key = "sw_l1_amounts"
        path = self.cache_dir / f"{key}.csv"
        cached = _load_csv(path)
        if cached is not None and not self.force_refresh:
            self._record(key, "cache", "T+0", cached)
            return cached

        info_path = self.cache_dir / "sw_l1_info.csv"
        if info_path.exists() and not self.force_refresh:
            sw_info = pd.read_csv(info_path, encoding="utf-8")
        else:
            sw_info = _retry(lambda: ak.index_first_info_sw())
            _save_csv(sw_info, info_path)

        series_map: dict[str, pd.Series] = {}
        ok_cnt = 0
        for _, row in sw_info.iterrows():
            code = str(row["行业代码"]).split(".")[0]
            name = str(row["行业名称"]).strip()
            ind_path = self.cache_dir / "sw" / f"{code}.csv"
            ind_cached = _load_csv(ind_path)
            if ind_cached is not None and not self.force_refresh:
                df_i = ind_cached
            else:
                try:
                    raw_i = _retry(lambda c=code: ak.index_hist_sw(symbol=c, period="day"), attempts=2, base_delay=1.5)
                    df_i = pd.DataFrame(
                        {
                            "date": pd.to_datetime(raw_i["日期"]).dt.strftime("%Y-%m-%d"),
                            "close": pd.to_numeric(raw_i["收盘"], errors="coerce"),
                            "amount": pd.to_numeric(raw_i["成交额"], errors="coerce"),
                        }
                    ).dropna(subset=["date"]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
                    _save_csv(df_i, ind_path)
                    time.sleep(random.uniform(0.12, 0.30))
                except Exception as e:
                    logger.warning("申万行业 %s(%s) 拉取失败: %s", name, code, e)
                    if ind_cached is not None:
                        df_i = ind_cached
                    else:
                        continue
            if not df_i.empty:
                series_map[name] = df_i.set_index("date")["amount"]
                ok_cnt += 1

        if not series_map:
            if cached is not None:
                self._record(key, "cache_fallback", "T+0", cached, status="LAGGING", error="all sw failed")
                return cached
            self._record(key, "index_hist_sw", "T+0", None, status="FAILED", error="all sw failed")
            raise RuntimeError("申万 31 一级行业数据全部拉取失败")

        merged = pd.DataFrame(series_map).sort_index()
        merged.index.name = "date"
        merged = merged.reset_index()
        _save_csv(merged, path)
        status = "OK" if ok_cnt >= 28 else "LAGGING"
        self._record(key, f"index_hist_sw({ok_cnt}/31)", "T+0", merged, status=status)
        return merged

    # ------------------------------------------------------------------
    # 12. 手动维护：居民储蓄存款（住户存款，月频）
    # ------------------------------------------------------------------
    def get_household_deposit(self) -> pd.DataFrame:
        key = "household_deposit"
        path = PROJECT_ROOT / "data" / "manual_household_deposit.csv"
        if not path.exists():
            self._record(key, "manual_csv", "M", None, status="FAILED", error="file not found")
            return pd.DataFrame(columns=["month", "household_deposit_trillion_cny"])
        df = pd.read_csv(path, comment="#", encoding="utf-8")
        df["month"] = df["month"].astype(str).str.strip()
        df["household_deposit_trillion_cny"] = pd.to_numeric(df["household_deposit_trillion_cny"], errors="coerce")
        df = df.dropna().drop_duplicates(subset=["month"]).sort_values("month").reset_index(drop=True)
        df["date"] = df["month"] + "-01"
        self._record(key, "manual_household_deposit.csv", "M", df)
        return df

    # ------------------------------------------------------------------
    # 13. 分级新鲜度 SLA 评估
    # ------------------------------------------------------------------
    def evaluate_sla(self, latest_trade_date: date, prev_trade_date: date | None = None, sla_cfg: dict | None = None) -> dict:
        cfg = sla_cfg or {}
        hk_max_days = int(cfg.get("hk_lag_calendar_days", 3))
        deposit_max_days = int(cfg.get("household_deposit_max_days", 65))

        t0_str = latest_trade_date.isoformat()
        t1_str = (prev_trade_date or latest_trade_date).isoformat()
        today = date.today()

        summary_items = []
        t0_lagging = []
        failed = []

        for h in self.health.values():
            st = h.status
            if st != "FAILED" and h.last_date:
                if h.sla == "T+0":
                    if h.last_date < t0_str:
                        st = "LAGGING"
                elif h.sla == "T+1":
                    if h.last_date < t1_str:
                        st = "LAGGING"
                elif h.sla == "HK":
                    lag = (latest_trade_date - pd.Timestamp(h.last_date).date()).days
                    if lag > hk_max_days:
                        st = "LAGGING"
                elif h.sla == "M":
                    lag = (today - pd.Timestamp(h.last_date).date()).days
                    limit = deposit_max_days if h.key == "household_deposit" else 65
                    if lag > limit:
                        st = "LAGGING"
            h.status = st
            summary_items.append(h.to_dict())
            if st == "FAILED":
                failed.append(h.key)
            elif st == "LAGGING" and h.sla == "T+0":
                t0_lagging.append(h.key)

        return {
            "latest_trade_date": t0_str,
            "prev_trade_date": t1_str,
            "t0_all_fresh": len(t0_lagging) == 0 and len(failed) == 0,
            "t0_lagging_keys": t0_lagging,
            "failed_keys": failed,
            "items": summary_items,
        }

