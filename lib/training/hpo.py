"""HPO utilities (TimeSeriesSplit-based, no temporal leakage).

All HPO routines preserve time order — sklearn's TimeSeriesSplit is used so
the inner CV folds never train on data later than the validation slice.
"""
from __future__ import annotations
import json
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit


def tss_indices(n: int, n_splits: int):
    """Return list of (train_idx, val_idx) tuples using TimeSeriesSplit."""
    return list(TimeSeriesSplit(n_splits=n_splits).split(range(n)))


def time_ordered_inner_val_split(X, y, val_fraction: float = 0.15):
    """Split a TIME-ORDERED (X, y) into train/val using the LAST val_fraction
    rows as validation. Assumes input is already time-ordered."""
    n = len(X); n_val = max(1, int(n * val_fraction))
    return X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]


def load_or_run_hpo(out_dir: Path, key: str, run_fn, force: bool = False):
    """If out_dir/key.json exists and not force, load it. Otherwise run_fn() and save.
    run_fn must return a dict (JSON-serialisable best-params)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / f"{key}.json"
    if fp.exists() and not force:
        with open(fp, "r") as f:
            return json.load(f)
    best = run_fn()
    with open(fp, "w") as f:
        json.dump(best, f, indent=2, default=str)
    return best
