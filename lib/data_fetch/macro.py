"""Macro variable fetcher: VIX, MOVE, HY OAS, 10Y-2Y spread, Dollar Index.

VIX and MOVE come from yfinance (^VIX, ^MOVE). The FRED-sourced variables
(HY_OAS, T10Y2Y) can be pulled with pandas-datareader; if it isn't installed
we attempt direct CSV downloads from FRED's public API.

If the existing legacy CSV `data/bl_v3_dataset_63d.csv` is available, we
prefer to reuse its macro columns to avoid network round-trips. The macro
column set is unchanged from the prior pipeline (5 series).
"""
from __future__ import annotations
import io
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
import urllib.request

warnings.filterwarnings("ignore", category=FutureWarning)

MACRO_COLUMNS = ["VIX", "MOVE", "HY_OAS", "Spread_10Y2Y", "Dollar_Index"]
FRED_SERIES = {
    "HY_OAS":       "BAMLH0A0HYM2",   # ICE BofA US High Yield Index Option-Adjusted Spread
    "Spread_10Y2Y": "T10Y2Y",         # 10-Year minus 2-Year Treasury constant-maturity
}
YF_SERIES = {
    "VIX":          "^VIX",
    "MOVE":         "^MOVE",
    "Dollar_Index": "DX-Y.NYB",        # NYBOT US Dollar Index
}


def _fred_download(series_id: str, start: str, end: str) -> pd.Series:
    """Pull a daily FRED series via the public CSV endpoint."""
    url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
           f"&cosd={start}&coed={end}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "bl-pipeline/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode("utf-8")
    except Exception as e:
        raise RuntimeError(f"FRED download for {series_id} failed: {e}")
    df = pd.read_csv(io.StringIO(raw))
    # FRED's first column = date (header varies), second = value
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    s = pd.to_numeric(df[val_col], errors="coerce")
    return s.rename(series_id)


def fetch_yf_series(ticker: str, start: str, end: str) -> pd.Series:
    df = yf.download(ticker, start=start, end=end, progress=False,
                     auto_adjust=False, threads=False)
    if df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].astype(float)
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s


def fetch_macro_panel(
    start: str,
    end: str,
    cache_path: Path | None = None,
    force_refresh: bool = False,
    legacy_csv: Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Return a daily-indexed DataFrame with columns MACRO_COLUMNS.

    Sources (in order of preference):
      1. legacy CSV column re-use (fast, no network)
      2. parquet cache (if cache_path provided & exists)
      3. yfinance + FRED fresh download (network)
    """
    cols_needed = list(MACRO_COLUMNS)

    # 1. Legacy CSV re-use ---------------------------------------------------
    if legacy_csv is not None and Path(legacy_csv).exists() and not force_refresh:
        try:
            lc = pd.read_csv(legacy_csv, parse_dates=["Date"]).set_index("Date").sort_index()
            present = [c for c in cols_needed if c in lc.columns]
            if len(present) == len(cols_needed):
                lc = lc.loc[start:end, cols_needed].copy()
                if verbose:
                    print(f"[macro] reused legacy CSV: {legacy_csv.name}  "
                          f"{lc.index.min().date()}..{lc.index.max().date()}  rows={len(lc)}")
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    lc.to_parquet(cache_path)
                return lc
        except Exception as e:
            if verbose:
                print(f"[macro] legacy reuse failed: {e}")

    # 2. Parquet cache hit ---------------------------------------------------
    if cache_path is not None and cache_path.exists() and not force_refresh:
        df = pd.read_parquet(cache_path)
        df.index = pd.to_datetime(df.index)
        if df.index.min() <= pd.Timestamp(start) and df.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=10):
            if verbose:
                print(f"[macro] cache hit: {cache_path.name}  rows={len(df)}")
            return df.loc[start:end, cols_needed].copy()

    # 3. Fresh fetch ---------------------------------------------------------
    if verbose:
        print(f"[macro] fresh download {start}..{end}")
    series = {}
    for col, tic in YF_SERIES.items():
        try:
            series[col] = fetch_yf_series(tic, start, end)
            if verbose:
                print(f"  yf  {col:<14} {tic:<10} rows={len(series[col])}")
        except Exception as e:
            if verbose:
                print(f"  yf  {col:<14} {tic:<10} FAILED ({e}); filling NaN")
            series[col] = pd.Series(dtype=float)
    for col, fid in FRED_SERIES.items():
        try:
            series[col] = _fred_download(fid, start, end)
            if verbose:
                print(f"  fred {col:<14} {fid:<14} rows={len(series[col])}")
        except Exception as e:
            if verbose:
                print(f"  fred {col:<14} {fid:<14} FAILED ({e}); filling NaN")
            series[col] = pd.Series(dtype=float)

    df = pd.concat(series, axis=1).sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    # FRED's "." -> NaN already handled by pd.to_numeric in _fred_download
    df = df.ffill().bfill()
    df = df.loc[start:end, cols_needed]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path)
        if verbose:
            print(f"[macro] cached -> {cache_path}")
    return df
