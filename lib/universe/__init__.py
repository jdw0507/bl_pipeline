"""Universe specifications — pluggable historical membership for index components.

Supports time-varying asset universes (DJ30, SP500, custom). Each universe
exposes:
  - members_on(date)       -> list[str]  tickers active on `date`
  - active_window(ticker)  -> [(start, end), ...]   membership intervals
  - union(start, end)      -> list[str]  all tickers ever-member during window

The pipeline (predict.py, bl_modeling.py) reads the wide CSV with the *union*
of all ever-member tickers; for each date the active set is masked via NaN
in `MarketCap_Weight_<TICKER>`, which `bl_modeling` filters at decision time.
"""
from __future__ import annotations
from .base import UniverseSpec
from .dj30 import DJ30Universe
from .sp500 import SP500Universe

__all__ = ["UniverseSpec", "DJ30Universe", "SP500Universe"]
