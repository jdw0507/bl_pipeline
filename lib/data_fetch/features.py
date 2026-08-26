"""Per-asset technical indicators + forward returns.

Reuses the exact indicator formulas from the legacy pipeline so the new
DJ30/SP500 datasets are directly comparable with bl_v3 outputs.

Indicators (per asset):
  RSI_14            — 14-period Relative Strength Index (Wilder smoothing)
  StochRSI_14       — Stochastic RSI 14
  ROC_10            — 10-period Rate of Change
  TSI_25_13         — True Strength Index (long 25, short 13)
  DPO_20            — Detrended Price Oscillator, 20 with shift=11
  ATR_14_pct        — 14-period ATR / Close

Forward returns:
  Return_{h}d       — (Close[t+h] / Close[t]) - 1  for h in {5, 21, 63}
"""
from __future__ import annotations
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# indicator primitives
# ----------------------------------------------------------------------
def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0.0); dn = (-diff).clip(lower=0.0)
    roll_up = up.ewm(alpha=1.0 / n, adjust=False).mean()
    roll_dn = dn.ewm(alpha=1.0 / n, adjust=False).mean()
    rs = roll_up / roll_dn.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def stoch_rsi(close: pd.Series, n: int = 14) -> pd.Series:
    r = rsi(close, n)
    lo = r.rolling(n, min_periods=n).min()
    hi = r.rolling(n, min_periods=n).max()
    return (r - lo) / (hi - lo).replace(0.0, np.nan)


def roc(close: pd.Series, n: int = 10) -> pd.Series:
    return close.pct_change(n)


def tsi(close: pd.Series, long: int = 25, short: int = 13) -> pd.Series:
    pc = close.diff()
    apc = pc.abs()
    ema_long = _ema(pc, long); ema_long2 = _ema(ema_long, short)
    a_long = _ema(apc, long); a_long2 = _ema(a_long, short)
    return 100.0 * (ema_long2 / a_long2.replace(0.0, np.nan))


def dpo(close: pd.Series, n: int = 20) -> pd.Series:
    shift_n = int(n / 2 + 1)
    sma = close.rolling(n, min_periods=n).mean()
    return close.shift(shift_n) - sma


def atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    pc = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - pc).abs(),
        (low - pc).abs(),
    ], axis=1).max(axis=1)
    a = tr.ewm(alpha=1.0 / n, adjust=False).mean()
    return a / close.replace(0.0, np.nan)


# ----------------------------------------------------------------------
# panel build
# ----------------------------------------------------------------------
def make_features_one(ohlc: pd.DataFrame, horizons=(5, 21, 63)) -> pd.DataFrame:
    """Given OHLC df with cols Open/High/Low/Close/Volume, return wide indicator df.

    Output columns:
        Close, RSI_14, StochRSI_14, ROC_10, TSI_25_13, DPO_20, ATR_14_pct,
        Return_5d, Return_21d, Return_63d
    (MarketCap_USD / MarketCap_Weight are added later by the assembler.)
    """
    c = ohlc["Close"].astype(float)
    h = ohlc["High"].astype(float)
    l = ohlc["Low"].astype(float)
    out = pd.DataFrame(index=ohlc.index)
    out["Close"] = c
    out["RSI_14"] = rsi(c, 14)
    out["StochRSI_14"] = stoch_rsi(c, 14)
    out["ROC_10"] = roc(c, 10)
    out["TSI_25_13"] = tsi(c, 25, 13)
    out["DPO_20"] = dpo(c, 20)
    out["ATR_14_pct"] = atr_pct(h, l, c, 14)
    for hh in horizons:
        out[f"Return_{hh}d"] = c.shift(-hh) / c - 1.0
    return out


def compute_market_cap(close: pd.Series, shares: pd.Series) -> pd.Series:
    """MarketCap_USD = Close × Shares (aligned to close's index)."""
    return close * shares.reindex(close.index).ffill().bfill()
