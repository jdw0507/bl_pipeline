"""
bl_pipeline/lib/data_io.py
===========================
Self-contained data loading + walk-forward split helpers.
Extracted/adapted from src/data/csv_adapter.py and src/data/splitters.py.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable, Optional
import pandas as pd


def load_dataset(path: str | Path, date_col: str = "Date") -> pd.DataFrame:
    """Load the main wide-format dataset CSV; returns dataframe sorted by date."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if date_col not in df.columns:
        raise ValueError(f"date_col={date_col} missing")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.dropna(subset=[date_col]).drop_duplicates(subset=[date_col], keep="first")
    return df.sort_values(date_col).reset_index(drop=True)


def _infer_assets(df: pd.DataFrame, close_prefix="Close_", target_prefix="Return_5d_") -> list[str]:
    close_assets  = [c.replace(close_prefix, "")  for c in df.columns if c.startswith(close_prefix)]
    target_assets = [c.replace(target_prefix, "") for c in df.columns if c.startswith(target_prefix)]
    seen, out = set(), []
    for a in close_assets + target_assets:
        a = str(a).strip()
        if a and a not in seen:
            out.append(a); seen.add(a)
    return out


def _is_asset_specific(col: str, assets: Iterable[str], date_col: str) -> bool:
    if col == date_col: return False
    for a in sorted(set(assets), key=len, reverse=True):
        if col.endswith(f"_{a}"): return True
    return False


def _strip_asset_suffix(col: str, assets: Iterable[str]) -> str:
    for a in sorted(set(assets), key=len, reverse=True):
        suffix = f"_{a}"
        if col.endswith(suffix): return col[:-len(suffix)]
    return col


def build_asset_panel(
    df: pd.DataFrame,
    date_col: str = "Date",
    target_prefix: str = "Return_5d_",
    target_name: str = "target_5d",
    include_shared: bool = False,
    include_close: bool = False,
    dropna_target: bool = True,
) -> pd.DataFrame:
    """Convert wide-format dataset to long asset-panel with (date, asset, target_5d)."""
    if date_col not in df.columns:
        raise ValueError(f"date_col={date_col} missing")
    assets = _infer_assets(df, target_prefix=target_prefix)
    asset_columns = [c for c in df.columns if _is_asset_specific(c, assets, date_col)]
    shared_columns = [c for c in df.columns if c not in asset_columns and c != date_col]
    asset_feature_map = {a: [c for c in asset_columns if c.endswith(f"_{a}")] for a in assets}
    shared_cols = shared_columns if include_shared else []
    parts = []
    for a in assets:
        use_cols = [date_col] + asset_feature_map[a] + shared_cols
        part = df[use_cols].copy()
        part["asset"] = a
        rename = {}
        for col in asset_feature_map[a]:
            base = _strip_asset_suffix(col, assets)
            if col == f"{target_prefix}{a}":   rename[col] = target_name
            elif base == "Close":             rename[col] = "close"
            else:                              rename[col] = base
        part = part.rename(columns=rename).rename(columns={date_col: "date"})
        if not include_close and "close" in part.columns:
            part = part.drop(columns=["close"])
        if dropna_target and target_name in part.columns:
            part = part.dropna(subset=[target_name])
        parts.append(part)
    panel = pd.concat(parts, axis=0, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    return panel.sort_values(["date", "asset"]).reset_index(drop=True)


def build_expanding_walk_forward_splits(
    data: pd.DataFrame,
    initial_train_days: int,
    view_build_days: int,
    test_days: int,
    step_days: int,
    date_col: str = "date",
) -> pd.DataFrame:
    """Expanding-window walk-forward splits. train_start fixed at day 0; train_end grows.
    Returns DataFrame with columns: fold_id, model_train_start/end, view_start/end,
    test_start/end, n_model_train, n_view_build, n_test."""
    if date_col in data.columns:
        idx = pd.DatetimeIndex(sorted(pd.to_datetime(data[date_col]).dropna().unique()))
    else:
        idx = pd.DatetimeIndex(sorted(pd.to_datetime(data.index).dropna().unique()))
    n = len(idx)
    rows, fold_id, train_end_pos = [], 0, initial_train_days
    while True:
        view_start_pos = train_end_pos
        view_end_pos = view_start_pos + view_build_days - 1
        test_start_pos = view_end_pos + 1
        test_end_pos = test_start_pos + test_days - 1
        if test_end_pos >= n: break
        rows.append({
            "fold_id": fold_id,
            "model_train_start": idx[0],
            "model_train_end": idx[train_end_pos - 1],
            "view_start": idx[view_start_pos],
            "view_end": idx[view_end_pos],
            "test_start": idx[test_start_pos],
            "test_end": idx[test_end_pos],
            "n_model_train": train_end_pos,
            "n_view_build": view_build_days,
            "n_test": test_days,
        })
        fold_id += 1
        train_end_pos += step_days
    if not rows:
        raise ValueError("No expanding folds fit the data length.")
    return pd.DataFrame(rows)
