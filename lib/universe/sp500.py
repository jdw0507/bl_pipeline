"""S&P 500 historical universe.

Membership is reconstructed from Wikipedia's "List of S&P 500 companies" page
(current 500 + "Selected changes" table) by `_sp500_scrape.py`. Run that
module to refresh `_sp500_membership.json` if Wikipedia updates.

Wikipedia data is approximate — small mismatches (±20 from ideal 500) can
occur due to ticker renames (e.g. FB→META, GOOG/GOOGL split), and the
"Date added" column missing for some current members. For our BL pipeline
purposes, exact 500 count per date isn't required; the time-varying-universe
BL routine (`bl_modeling_tv.run_single_bl_tv`) operates on whatever active
subset has data at each rebalance date.
"""
from __future__ import annotations
import json
from pathlib import Path
from .base import UniverseSpec


_THIS = Path(__file__).resolve().parent
_JSON = _THIS / "_sp500_membership.json"


class SP500Universe(UniverseSpec):
    name = "SP500"
    membership = json.loads(_JSON.read_text(encoding="utf-8")) if _JSON.exists() else {}


if __name__ == "__main__":
    import pandas as pd
    u = SP500Universe()
    print(u.summary())
    for d in ["2013-02-14", "2015-06-01", "2018-12-31", "2020-08-31",
              "2024-01-01", "2026-04-02"]:
        n = u.n_members_on(d)
        flag = "OK" if 480 <= n <= 530 else f"!! {n} !!"
        print(f"  {d}: {n} members  {flag}")
