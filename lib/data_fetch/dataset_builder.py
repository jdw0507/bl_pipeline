"""Wide-format dataset assembler with time-varying universe mask.

Produces a CSV identical in structure to legacy `bl_v3_dataset_<h>d.csv` but
extended with: (a) all ever-member tickers as columns, (b) time-varying
MarketCap_Weight that sums to 1 over the *active* universe at each date.

Outputs:
    bl_v4_dataset_<universe>_<h>d.csv

Columns:
    Date, Close_T, RSI_14_T, StochRSI_14_T, ROC_10_T, TSI_25_13_T, DPO_20_T,
    ATR_14_pct_T, MarketCap_USD_T, MarketCap_Weight_T, Return_5d_T, Return_21d_T,
    Return_63d_T   (per ticker T in universe.union)
    plus shared: VIX, MOVE, HY_OAS, Spread_10Y2Y, Dollar_Index
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd

from ..universe.base import UniverseSpec
from .ohlc_yf import fetch_universe_ohlc, fetch_shares_outstanding
from .features import make_features_one, compute_market_cap
from .macro import fetch_macro_panel


PER_ASSET_FEATS = ["Close", "RSI_14", "StochRSI_14", "ROC_10",
                    "TSI_25_13", "DPO_20", "ATR_14_pct",
                    "MarketCap_USD", "MarketCap_Weight"]
RETURN_FEATS = lambda hh: [f"Return_{h}d" for h in hh]


def build_dataset(
    universe: UniverseSpec,
    start: str,
    end: str,
    out_csv: Path,
    ohlc_cache_dir: Path,
    macro_cache: Path | None = None,
    legacy_macro_csv: Path | None = None,
    horizons: Iterable[int] = (5, 21, 63),
    verbose: bool = True,
) -> pd.DataFrame:
    """Top-level builder. Returns the assembled wide DataFrame (also writes CSV).

    Time-varying-universe handling:
      For each (date, ticker), if ticker is NOT a member of `universe` at that
      date, ALL per-asset columns for that ticker on that date are set to NaN
      (including Close, indicators, returns, MarketCap_USD).
      MarketCap_Weight is computed per-date by normalising MarketCap_USD over
      the active members at that date (so it sums to 1.0 over the ~30 active).
    """
    out_csv = Path(out_csv); ohlc_cache_dir = Path(ohlc_cache_dir)

    # 1. ticker union ------------------------------------------------------
    tickers = universe.union(start, end)
    if verbose:
        print(f"[build] universe={universe.name}  union={len(tickers)} tickers  "
              f"span={start}..{end}")
        print(f"        members at start: {len(universe.members_on(start))} ; "
              f"at end: {len(universe.members_on(end))}")

    # 2. OHLC fetch --------------------------------------------------------
    if verbose:
        print(f"[build] fetching OHLC ({len(tickers)} tickers, cache={ohlc_cache_dir.name})")
    ohlc_by_t = fetch_universe_ohlc(tickers, start, end, ohlc_cache_dir, verbose=verbose)

    # 3. union trading-day index (use intersection of present tickers) -----
    all_dates = pd.DatetimeIndex(sorted(set().union(*(d.index for d in ohlc_by_t.values()))))
    all_dates = all_dates[(all_dates >= pd.Timestamp(start)) & (all_dates <= pd.Timestamp(end))]
    if verbose:
        print(f"[build] trading-day index: {len(all_dates)} days "
              f"({all_dates.min().date()}..{all_dates.max().date()})")

    # 4. membership mask ----------------------------------------------------
    mask = universe.as_membership_panel(all_dates)        # rows=dates, cols=tickers; bool
    # ensure mask columns match union
    for t in tickers:
        if t not in mask.columns:
            mask[t] = False
    mask = mask[tickers]

    # 5. per-asset feature panels -----------------------------------------
    out = pd.DataFrame(index=all_dates)
    horizons = list(horizons)
    for tic in tickers:
        ohlc = ohlc_by_t.get(tic)
        if ohlc is None or ohlc.empty:
            # write all-NaN columns for this ticker
            for f in PER_ASSET_FEATS + RETURN_FEATS(horizons):
                out[f"{f}_{tic}"] = np.nan
            continue
        feat = make_features_one(ohlc, horizons=horizons).reindex(all_dates)
        # shares & market cap
        try:
            sh = fetch_shares_outstanding(tic, all_dates, ohlc_cache_dir)
            mcap = compute_market_cap(feat["Close"], sh)
        except Exception:
            mcap = pd.Series(np.nan, index=all_dates)
        feat["MarketCap_USD"] = mcap
        feat["MarketCap_Weight"] = np.nan   # filled below across all tickers

        # apply universe membership mask (non-member dates -> NaN)
        active = mask[tic].reindex(all_dates).fillna(False).values
        feat.loc[~active, :] = np.nan

        # rename and merge
        feat = feat.rename(columns={c: f"{c}_{tic}" for c in feat.columns})
        out = out.join(feat, how="left")

    # 6. MarketCap_Weight (per date, normalised over active members) ------
    mcap_cols = [f"MarketCap_USD_{t}" for t in tickers]
    weight_cols = [f"MarketCap_Weight_{t}" for t in tickers]
    mcap_df = out[mcap_cols].copy()
    mcap_df.columns = tickers
    sum_active = mcap_df.sum(axis=1, skipna=True)
    weight_df = mcap_df.div(sum_active.replace(0.0, np.nan), axis=0)
    # weights for non-active tickers are NaN by construction (mcap was NaN)
    weight_df = weight_df.fillna(0.0)
    weight_df.columns = weight_cols
    # but: enforce NaN for non-member dates so downstream knows it's inactive
    for t, col in zip(tickers, weight_cols):
        active = mask[t].reindex(all_dates).fillna(False).values
        weight_df.loc[~active, col] = np.nan
    out[weight_cols] = weight_df

    # 7. macro variables ---------------------------------------------------
    macro = fetch_macro_panel(start, end, cache_path=macro_cache,
                               legacy_csv=legacy_macro_csv, verbose=verbose)
    macro = macro.reindex(all_dates).ffill().bfill()
    out = out.join(macro, how="left")

    # 8. write -----------------------------------------------------------
    out = out.sort_index()
    out.index.name = "Date"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(out_csv, index=False)
    if verbose:
        print(f"[build] wrote {out_csv}  rows={len(out)}  cols={out.shape[1] + 1}")
        # quick sanity: count active members per fold-start
        for d in [start, all_dates[len(all_dates)//4],
                  all_dates[len(all_dates)//2],
                  all_dates[3*len(all_dates)//4], end]:
            try:
                n = universe.n_members_on(d)
                print(f"        {pd.Timestamp(d).date()}: {n} active members")
            except Exception:
                pass
    return out
