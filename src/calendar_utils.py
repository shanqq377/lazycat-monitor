"""A股交易日历与调仓日判定工具。"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd


class TradeCalendar:
    """基于新浪交易日历缓存的交易日与月末/季末/次月首日判定器。"""

    def __init__(self, trade_dates: Iterable[date | str | pd.Timestamp]) -> None:
        parsed = sorted({pd.Timestamp(d).date() for d in trade_dates})
        if not parsed:
            raise ValueError("trade_dates 不能为空")
        self.dates: list[date] = parsed
        self.date_set: set[date] = set(parsed)
        self._index_map: dict[date, int] = {d: i for i, d in enumerate(parsed)}

    @classmethod
    def from_csv(cls, path: Path) -> "TradeCalendar":
        df = pd.read_csv(path, encoding="utf-8")
        col = "trade_date" if "trade_date" in df.columns else df.columns[0]
        return cls(df[col].tolist())

    def is_trade_date(self, d: date | str | pd.Timestamp) -> bool:
        return pd.Timestamp(d).date() in self.date_set

    def latest_trade_date_on_or_before(self, d: date | str | pd.Timestamp | None = None) -> date:
        target = date.today() if d is None else pd.Timestamp(d).date()
        # 二分或逆序扫描（列表约 9000 条，逆序很快）
        for td in reversed(self.dates):
            if td <= target:
                return td
        return self.dates[0]

    def next_trade_date(self, d: date | str | pd.Timestamp) -> date | None:
        td = pd.Timestamp(d).date()
        idx = self._index_map.get(td)
        if idx is not None:
            return self.dates[idx + 1] if idx + 1 < len(self.dates) else None
        for cand in self.dates:
            if cand > td:
                return cand
        return None

    def is_month_end(self, d: date | str | pd.Timestamp) -> bool:
        td = pd.Timestamp(d).date()
        if td not in self.date_set:
            return False
        nxt = self.next_trade_date(td)
        if nxt is None:
            # 若已是日历末尾，用自然月最后工作日近似判断
            return (td + pd.Timedelta(days=1)).month != td.month
        return nxt.month != td.month

    def is_quarter_end(self, d: date | str | pd.Timestamp) -> bool:
        td = pd.Timestamp(d).date()
        return td.month in (3, 6, 9, 12) and self.is_month_end(td)

    def is_month_start(self, d: date | str | pd.Timestamp) -> bool:
        td = pd.Timestamp(d).date()
        idx = self._index_map.get(td)
        if idx is None:
            return False
        if idx == 0:
            return True
        return self.dates[idx - 1].month != td.month

    def month_end_dates(self, start: str | date | None = None, end: str | date | None = None) -> list[date]:
        s = pd.Timestamp(start).date() if start else self.dates[0]
        e = pd.Timestamp(end).date() if end else self.dates[-1]
        sub = [d for d in self.dates if s <= d <= e]
        if not sub:
            return []
        out: list[date] = []
        for i in range(len(sub) - 1):
            if sub[i + 1].month != sub[i].month:
                out.append(sub[i])
        # 如果最后一个日期本身就是自然月末交易日也纳入
        if self.is_month_end(sub[-1]):
            out.append(sub[-1])
        return out

    def days_to_next_month_end(self, d: date | str | pd.Timestamp) -> int:
        td = self.latest_trade_date_on_or_before(d)
        if self.is_month_end(td):
            return 0
        idx = self._index_map[td]
        cur_m = td.month
        cnt = 0
        for j in range(idx + 1, len(self.dates)):
            if self.dates[j].month != cur_m:
                break
            cnt += 1
        return cnt

    def describe_day(self, d: date | str | pd.Timestamp | None = None) -> dict:
        td = self.latest_trade_date_on_or_before(d)
        return {
            "trade_date": td.isoformat(),
            "is_month_end": self.is_month_end(td),
            "is_quarter_end": self.is_quarter_end(td),
            "is_month_start": self.is_month_start(td),
            "trade_days_to_month_end": self.days_to_next_month_end(td),
            "checked_at": datetime.now().isoformat(timespec="seconds"),
        }
