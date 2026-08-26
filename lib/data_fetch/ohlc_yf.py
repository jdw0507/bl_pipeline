"""yfinance OHLC + share-count fetcher with parquet caching.

Reusable across universes (DJ30, SP500, custom). Per-ticker cache survives
across runs, so a re-fetch only downloads new tickers or appends new dates.

Data sources (in order of preference for each call):
  1. yfinance with the CANONICAL (renamed) ticker if applicable — this
     mitigates survivorship bias for name-change events (UTX→RTX, FB→META,
     GOOG→GOOGL share-class collapse etc.) by fetching the successor's
     full history under the new ticker.
  2. yfinance with the original ticker as-is.
  3. stooq.com fallback if free access works (currently API-key-gated for
     non-listed tickers; kept as scaffold for future).
"""
from __future__ import annotations
import io
import time
import warnings
import urllib.request
import urllib.error
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)


# --------------------------------------------------------------------------
# Hand-curated ticker rename map (legacy → successor).
# Used for survivorship-bias mitigation when fetching historical OHLC.
# When an old ticker fails on yfinance, we retry under the successor name.
# Only true name changes (same continuing entity) — not spin-offs/mergers
# that change the underlying economics.
# --------------------------------------------------------------------------
TICKER_RENAMES = {
    # finance / industrial
    "UTX":  "RTX",       # United Technologies -> Raytheon Technologies (2020-04-03)
    "RTN":  "RTX",       # Raytheon Co -> RTX (2020-04-03 merger)
    # social / tech
    "FB":   "META",      # Facebook -> Meta (2022-06-09)
    "GOOG": "GOOGL",     # share-class collapse approximation
    # consumer
    "ANTM": "ELV",       # Anthem -> Elevance Health (2022-06-28)
    "VIAB": "PARA",      # Viacom -> Paramount Global (2022-02-16)
    "CBS":  "PARA",      # CBS Corp -> ViacomCBS -> Paramount Global
    "NYX":  "ICE",       # NYSE Group -> Intercontinental Exchange (2013 acq.)
    "MJN":  "RB.L",      # Mead Johnson -> Reckitt Benckiser (UK, can't really get)
    # energy / rebrands
    "ESV":  "VAL",       # Ensco -> Valaris (then bankruptcy)
    "BHGE": "BKR",       # Baker Hughes GE -> Baker Hughes Co
    # NOTE: True bankruptcies / privatizations / dissolved entities (WBA after
    # 2025 take-private, YHOO/AABA, ABMD-acquired-by-JNJ etc.) have no usable
    # successor — they remain in the "completely-NaN" cohort.
}


# --------------------------------------------------------------------------
# Stooq fallback (currently gated by API key for most useful tickers, but
# kept as a scaffold; can be enabled by passing api_key=)
# --------------------------------------------------------------------------
def _stooq_url(ticker: str, start: str, end: str, api_key: str | None = None) -> str:
    sym = ticker.lower().replace(".", "-")
    if not sym.endswith(".us"): sym = f"{sym}.us"
    s = pd.Timestamp(start).strftime("%Y%m%d")
    e = pd.Timestamp(end).strftime("%Y%m%d")
    base = f"https://stooq.com/q/d/l/?s={sym}&d1={s}&d2={e}&i=d"
    return f"{base}&apikey={api_key}" if api_key else base


def fetch_one_ohlc_stooq(ticker: str, start: str, end: str,
                          api_key: str | None = None) -> pd.DataFrame:
    url = _stooq_url(ticker, start, end, api_key)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode("utf-8")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return pd.DataFrame()
    if not raw or raw.strip().lower().startswith("<!doctype") \
            or "No data" in raw or "Get your apikey" in raw:
        return pd.DataFrame()
    try:
        df = pd.read_csv(io.StringIO(raw))
    except Exception:
        return pd.DataFrame()
    if df.empty or "Date" not in df.columns:
        return pd.DataFrame()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    cols_needed = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    if "Close" not in cols_needed:
        return pd.DataFrame()
    df = df[cols_needed].astype(float)
    df.index = df.index.tz_localize(None)
    return df


def fetch_one_ohlc(
    ticker: str,
    start: str,
    end: str,
    cache_dir: Path,
    force_refresh: bool = False,
    pause_s: float = 0.05,
    use_stooq_fallback: bool = True,
) -> pd.DataFrame:
    """Fetch one ticker's adjusted OHLC; cache to <cache_dir>/<ticker>.parquet.

    Two-stage:
      1. yfinance (handles ~80% of universe — current/listed tickers)
      2. stooq.com fallback if (1) returns empty (delisted tickers etc.)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"{ticker}.parquet"

    # cache hit + covers requested span?
    if fp.exists() and not force_refresh:
        df = pd.read_parquet(fp)
        df.index = pd.to_datetime(df.index)
        s_have, e_have = df.index.min(), df.index.max()
        if s_have <= pd.Timestamp(start) and e_have >= pd.Timestamp(end) - pd.Timedelta(days=5):
            return df.loc[start:end].copy()

    def _try_yf(t):
        try:
            d = yf.download(t, start=start, end=end,
                            auto_adjust=True, progress=False, threads=False)
        except Exception:
            return pd.DataFrame()
        if d is None or d.empty:
            return pd.DataFrame()
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d.index = pd.to_datetime(d.index).tz_localize(None)
        d = d[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in d.columns]].astype(float)
        return d

    # ---- attempt 1: yfinance with original ticker ----
    df = _try_yf(ticker)
    time.sleep(pause_s)
    if "Close" in df.columns and len(df) >= 50:
        df.to_parquet(fp)
        return df.loc[start:end].copy()

    # ---- attempt 2: yfinance with renamed successor ticker (if known) ----
    successor = TICKER_RENAMES.get(ticker.upper())
    if successor:
        df_r = _try_yf(successor)
        time.sleep(pause_s)
        if "Close" in df_r.columns and len(df_r) >= 50:
            # mark provenance for transparency
            df_r.attrs["source"] = f"yf_renamed_from_{ticker}_to_{successor}"
            df_r.to_parquet(fp)
            return df_r.loc[start:end].copy()

    # ---- attempt 3: stooq (works only if API key supplied; kept for future) ----
    if use_stooq_fallback:
        df_s = fetch_one_ohlc_stooq(ticker, start, end)
        if not df_s.empty and len(df_s) >= 50:
            df_s.attrs["source"] = "stooq"
            df_s.to_parquet(fp)
            return df_s.loc[start:end].copy()

    return pd.DataFrame()


def fetch_shares_outstanding(
    ticker: str,
    dates: pd.DatetimeIndex,
    cache_dir: Path,
    force_refresh: bool = False,
) -> pd.Series:
    """Return a Series of approximate shares-outstanding aligned to `dates`.

    yfinance's `get_shares_full` returns sparse historical snapshots; we
    forward-fill / back-fill to all trading days. Falls back to current
    `fast_info.shares` if history unavailable.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"{ticker}__shares.parquet"

    if fp.exists() and not force_refresh:
        s = pd.read_parquet(fp).iloc[:, 0]
        s.index = pd.to_datetime(s.index).tz_localize(None)
        return s.reindex(dates).ffill().bfill()

    try:
        tk = yf.Ticker(ticker)
        sh = tk.get_shares_full(start="2000-01-01")
        if sh is None or len(sh) == 0:
            raise RuntimeError("empty share history")
        sh.index = pd.to_datetime(sh.index).tz_localize(None)
        sh = sh.sort_index()
        sh = sh[~sh.index.duplicated(keep="last")]
        out = sh.astype(float).rename("shares")
    except Exception:
        # fallback: constant from fast_info
        try:
            cur = float(yf.Ticker(ticker).fast_info.get("shares") or np.nan)
        except Exception:
            cur = np.nan
        out = pd.Series([cur], index=[dates[-1]], name="shares")

    out.to_frame().to_parquet(fp)
    return out.reindex(dates).ffill().bfill()


def fetch_universe_ohlc(
    tickers: Iterable[str],
    start: str,
    end: str,
    cache_dir: Path,
    force_refresh: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Fetch OHLC for many tickers, returning {ticker: dataframe}.

    Missing/empty tickers are reported but not fatal — caller decides.
    """
    out = {}
    failed = []
    for i, t in enumerate(tickers, 1):
        try:
            df = fetch_one_ohlc(t, start, end, cache_dir, force_refresh=force_refresh)
            if len(df) < 50:
                failed.append((t, f"only {len(df)} rows"))
                continue
            out[t] = df
            if verbose:
                print(f"  [{i:3d}] {t:<6} {df.index.min().date()}..{df.index.max().date()}  rows={len(df):>5}")
        except Exception as e:
            failed.append((t, str(e)[:80]))
            if verbose:
                print(f"  [{i:3d}] {t:<6} FAILED: {e}")
    if failed and verbose:
        print(f"  ({len(failed)} ticker(s) skipped or short)")
    return out
