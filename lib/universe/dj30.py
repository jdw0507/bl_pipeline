"""Dow Jones Industrial Average — historical 30-component membership.

Covers the 2013-2026 study window. Each ticker maps to one or more
[start_date, end_date_exclusive) intervals during which it was a DJIA component.
Use "9999-01-01" sentinel for "still a member as of cutoff".

References for compositional changes:
- 2013-09-23: GS, V, NKE replaced BAC, HPQ, AA
- 2015-03-19: AAPL replaced T (AT&T)
- 2018-06-26: WBA replaced GE
- 2019-04-02: DOW replaced DWDP (DowDuPont split)
- 2020-08-31: CRM, AMGN, HON replaced XOM, PFE, RTX (was UTX before Raytheon merger)
- 2024-02-26: AMZN replaced WBA
- 2024-09-23: SHW replaced DOW
- 2024-11-08: NVDA replaced INTC

The 30 stocks that were DJIA on 2013-01-02 (start of our reference window),
ordered alphabetically:
    AA (Alcoa), AXP, BA, BAC, CAT, CSCO, CVX, DD, DIS, GE, HD, HPQ, IBM,
    INTC, JNJ, JPM, KO, MCD, MMM, MRK, MSFT, PFE, PG, T, TRV, UNH, UTX,
    VZ, WMT, XOM
"""
from __future__ import annotations
from .base import UniverseSpec


_ETERNITY = "9999-01-01"


class DJ30Universe(UniverseSpec):
    name = "DJ30"

    # Each ticker's membership intervals during the 2013-01-01..2026-12-31 window.
    # Start dates earlier than 2013-01-02 are clamped to 2013-01-02 (our study start).
    # All "end" dates are *exclusive* (typical convention for date ranges).
    membership = {
        # ---------- members on 2013-01-02 ----------
        "AA":   [("2013-01-02", "2013-09-23")],                   # Alcoa, removed 2013-09-23
        "AXP":  [("2013-01-02", _ETERNITY)],                       # since 1982
        "BA":   [("2013-01-02", _ETERNITY)],                       # since 1987
        "BAC":  [("2013-01-02", "2013-09-23")],                   # removed 2013-09-23
        "CAT":  [("2013-01-02", _ETERNITY)],                       # since 1991
        "CSCO": [("2013-01-02", _ETERNITY)],                       # since 2009-06-08
        "CVX":  [("2013-01-02", _ETERNITY)],                       # since 2008-02-19
        "DD":   [("2013-01-02", "2017-09-01")],                   # DuPont, became DWDP 2017-09-01
        "DIS":  [("2013-01-02", _ETERNITY)],                       # since 1991
        "GE":   [("2013-01-02", "2018-06-26")],                   # removed 2018-06-26
        "HD":   [("2013-01-02", _ETERNITY)],                       # since 1999
        "HPQ":  [("2013-01-02", "2013-09-23")],                   # removed 2013-09-23
        "IBM":  [("2013-01-02", _ETERNITY)],                       # since 1979
        "INTC": [("2013-01-02", "2024-11-08")],                   # removed 2024-11-08
        "JNJ":  [("2013-01-02", _ETERNITY)],                       # since 1997
        "JPM":  [("2013-01-02", _ETERNITY)],                       # since 1991 (as Chemical Bank chain)
        "KO":   [("2013-01-02", _ETERNITY)],                       # since 1987
        "MCD":  [("2013-01-02", _ETERNITY)],                       # since 1985
        "MMM":  [("2013-01-02", _ETERNITY)],                       # since 1976 (originally MMM via TWA)
        "MRK":  [("2013-01-02", _ETERNITY)],                       # since 1979
        "MSFT": [("2013-01-02", _ETERNITY)],                       # since 1999
        "PFE":  [("2013-01-02", "2020-08-31")],                   # removed 2020-08-31
        "PG":   [("2013-01-02", _ETERNITY)],                       # since 1932
        "T":    [("2013-01-02", "2015-03-19")],                   # AT&T, removed 2015-03-19
        "TRV":  [("2013-01-02", _ETERNITY)],                       # since 2009-06-08
        "UNH":  [("2013-01-02", _ETERNITY)],                       # since 2012-09-24
        # UTX (United Technologies) -> RTX on 2020-04-03. Recovered via ticker
        # rename map (UTX -> RTX in lib/data_fetch/ohlc_yf.py): yfinance returns
        # RTX's full history under the UTX entry, which is the same continuing
        # entity (Raytheon Tech kept UTX shareholders).
        "UTX":  [("2013-01-02", "2020-04-03")],
        "VZ":   [("2013-01-02", _ETERNITY)],                       # since 2004-04-08
        "WMT":  [("2013-01-02", _ETERNITY)],                       # since 1997-03-17
        "XOM":  [("2013-01-02", "2020-08-31")],                   # removed 2020-08-31

        # ---------- 2013-09-23 additions ----------
        "GS":   [("2013-09-23", _ETERNITY)],
        "V":    [("2013-09-23", _ETERNITY)],                       # Visa
        "NKE":  [("2013-09-23", _ETERNITY)],

        # ---------- 2015-03-19 ----------
        "AAPL": [("2015-03-19", _ETERNITY)],

        # ---------- 2017-09-01 (DowDuPont) ----------
        # NOTE: DWDP (DowDuPont) is omitted because yfinance no longer serves
        # historical data for the delisted ticker. This creates an 18-month
        # data hole for that DJIA slot (2017-09-01 ~ 2019-04-02), which we
        # accept; bl_modeling_tv handles variable active-member counts.
        # "DWDP": [("2017-09-01", "2019-04-02")],

        # ---------- 2018-06-26 ----------
        # WBA (Walgreens Boots Alliance) — taken private 2025, yfinance dropped
        # historical data. Drop and accept 29 active members during 2018-2024.
        # "WBA":  [("2018-06-26", "2024-02-26")],

        # ---------- 2019-04-02 (Dow Inc split) ----------
        "DOW":  [("2019-04-02", "2024-09-23")],                   # Dow Inc

        # ---------- 2020-04-03 (RTX rename) ----------
        "RTX":  [("2020-04-03", "2020-08-31")],                   # Raytheon Technologies, briefly in DJIA

        # ---------- 2020-08-31 ----------
        "CRM":  [("2020-08-31", _ETERNITY)],
        "AMGN": [("2020-08-31", _ETERNITY)],
        "HON":  [("2020-08-31", _ETERNITY)],

        # ---------- 2024-02-26 ----------
        "AMZN": [("2024-02-26", _ETERNITY)],

        # ---------- 2024-09-23 ----------
        "SHW":  [("2024-09-23", _ETERNITY)],

        # ---------- 2024-11-08 ----------
        "NVDA": [("2024-11-08", _ETERNITY)],
    }


if __name__ == "__main__":
    # Sanity check: should be exactly 30 members at any point.
    import pandas as pd
    u = DJ30Universe()
    print(u.summary())
    print(f"Union size: {len(u.union())}")
    dates_to_check = ["2013-02-14", "2013-09-23", "2015-03-19", "2018-06-26",
                      "2019-04-02", "2020-08-31", "2024-02-26", "2024-11-08",
                      "2026-04-02"]
    print()
    for d in dates_to_check:
        n = u.n_members_on(d); members = u.members_on(d)
        flag = "OK" if n == 30 else f"!! {n} members !!"
        print(f"  {d}: {n} members  {flag}")
        if n != 30:
            print(f"    members: {members}")
