"""Abstract universe spec — define once, reuse for DJ30, SP500, custom."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Iterable
import pandas as pd


class UniverseSpec(ABC):
    """A time-varying asset universe.

    Subclasses encode the historical membership as a dict
        {ticker: [(start_date, end_date_exclusive), ...]}
    and inherit `members_on`, `active_window`, `union`, `as_membership_panel`.
    """

    name: str = "abstract"

    # subclasses set this; format = {ticker: [(start_iso, end_iso_exclusive), ...]}
    # use "9999-01-01" for "currently active".
    membership: dict[str, list[tuple[str, str]]] = {}

    # ---- ticker queries ----
    def members_on(self, date) -> list[str]:
        """Tickers active on a single date (inclusive of start, exclusive of end)."""
        d = pd.Timestamp(date)
        out = []
        for tic, intervals in self.membership.items():
            for s, e in intervals:
                if pd.Timestamp(s) <= d < pd.Timestamp(e):
                    out.append(tic); break
        return sorted(out)

    def active_window(self, ticker: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        intervals = self.membership.get(ticker, [])
        return [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in intervals]

    def union(self, start=None, end=None) -> list[str]:
        """All tickers that were a member at any time within [start, end]."""
        if start is None and end is None:
            return sorted(self.membership.keys())
        s = pd.Timestamp(start) if start is not None else pd.Timestamp.min
        e = pd.Timestamp(end)   if end   is not None else pd.Timestamp.max
        out = []
        for tic, intervals in self.membership.items():
            for a, b in intervals:
                a = pd.Timestamp(a); b = pd.Timestamp(b)
                if not (b <= s or a >= e):    # interval overlaps [s,e]
                    out.append(tic); break
        return sorted(out)

    # ---- panel form ----
    def as_membership_panel(self, dates: Iterable) -> pd.DataFrame:
        """Boolean membership panel: index=dates, columns=union tickers."""
        dates = pd.DatetimeIndex(dates)
        tickers = self.union(dates.min(), dates.max())
        m = pd.DataFrame(False, index=dates, columns=tickers)
        for t in tickers:
            for s, e in self.active_window(t):
                mask = (dates >= s) & (dates < e)
                if mask.any():
                    m.loc[mask, t] = True
        return m

    def n_members_on(self, date) -> int:
        return len(self.members_on(date))

    def summary(self) -> str:
        all_tics = self.union()
        ranges = [(t, len(self.active_window(t))) for t in all_tics]
        return (f"<{self.name}: {len(all_tics)} ever-member tickers, "
                f"{sum(n for _,n in ranges)} membership intervals>")
