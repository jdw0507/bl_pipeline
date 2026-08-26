"""Random Forest walk-forward training.

Tree-based, scale-invariant. Uses bootstrap=True and max_features='sqrt' for
classical Breiman (2001) random forest with feature subsampling.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from .calibration import add_per_prediction_metrics


def train_rf_walk_forward(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    feat_cols: list,
    params: dict,
    model_name: str = "RandomForest",
    fillna_value: float = 0.0,
    target_col: str = "target_5d",
) -> pd.DataFrame:
    """RandomForestRegressor walk-forward."""
    rows = []
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel[feat_cols] = panel[feat_cols].fillna(fillna_value)

    for sr in splits.itertuples(index=False):
        train_mask = (panel["date"] >= sr.model_train_start) & (panel["date"] <= sr.model_train_end)
        train = panel[train_mask].dropna(subset=[target_col])
        if len(train) == 0: continue
        X_train = train[feat_cols].values
        y_train = train[target_col].values

        t0 = time.time()
        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)
        fit_secs = time.time() - t0

        for split_name, attr_start, attr_end in [
            ("view_build", sr.view_start, sr.view_end),
            ("test",       sr.test_start, sr.test_end),
        ]:
            mask = (panel["date"] >= attr_start) & (panel["date"] <= attr_end)
            sub = panel[mask]
            if len(sub) == 0: continue
            preds = np.asarray(model.predict(sub[feat_cols].values)).reshape(-1)
            for (_, r), yhat in zip(sub.iterrows(), preds):
                rows.append({
                    "date": r["date"], "asset": r["asset"],
                    "y_pred": float(yhat),
                    "y_true": float(r[target_col]) if pd.notna(r[target_col]) else np.nan,
                    "fold_id": int(sr.fold_id),
                    "evaluation_split": split_name,
                    "model": model_name,
                })
        print(f"  [fold {sr.fold_id}] train={len(train):,}  fit={fit_secs:.1f}s")

    return add_per_prediction_metrics(pd.DataFrame(rows))


def train_rf_walk_forward_hpo(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    feat_cols: list,
    param_distributions: dict,
    n_iter: int = 20,
    cv_splits: int = 3,
    base_params: dict | None = None,
    model_name: str = "RandomForest",
    fillna_value: float = 0.0,
    target_col: str = "target_5d",
    random_state: int = 42,
) -> pd.DataFrame:
    """Per-fold HPO: RandomizedSearchCV(RF) with TimeSeriesSplit on model_train."""
    rows = []
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel[feat_cols] = panel[feat_cols].fillna(fillna_value)
    base_params = base_params or {}

    for sr in splits.itertuples(index=False):
        train_mask = (panel["date"] >= sr.model_train_start) & (panel["date"] <= sr.model_train_end)
        train = panel[train_mask].dropna(subset=[target_col]).sort_values("date")
        if len(train) == 0: continue
        X_train = train[feat_cols].values
        y_train = train[target_col].values

        t0 = time.time()
        rf = RandomForestRegressor(random_state=random_state, n_jobs=-1, **base_params)
        rs = RandomizedSearchCV(
            rf, param_distributions, n_iter=n_iter,
            cv=TimeSeriesSplit(n_splits=cv_splits),
            scoring="neg_mean_squared_error",
            n_jobs=1,  # RF already uses n_jobs=-1 internally; nested parallel can OOM
            random_state=random_state, refit=True,
        )
        rs.fit(X_train, y_train)
        model = rs.best_estimator_
        fit_secs = time.time() - t0

        for split_name, attr_start, attr_end in [
            ("view_build", sr.view_start, sr.view_end),
            ("test",       sr.test_start, sr.test_end),
        ]:
            mask = (panel["date"] >= attr_start) & (panel["date"] <= attr_end)
            sub = panel[mask]
            if len(sub) == 0: continue
            preds = np.asarray(model.predict(sub[feat_cols].values)).reshape(-1)
            for (_, r), yhat in zip(sub.iterrows(), preds):
                rows.append({
                    "date": r["date"], "asset": r["asset"],
                    "y_pred": float(yhat),
                    "y_true": float(r[target_col]) if pd.notna(r[target_col]) else np.nan,
                    "fold_id": int(sr.fold_id),
                    "evaluation_split": split_name,
                    "model": model_name,
                })
        print(f"  [fold {sr.fold_id}] train={len(train):,}  fit={fit_secs:.0f}s  best: {rs.best_params_}")

    return add_per_prediction_metrics(pd.DataFrame(rows))
