"""Basic MLP (feedforward neural network) walk-forward.

Uses sklearn's MLPRegressor — the textbook "vanilla MLP" used in
Gu-Kelly-Xiu (2020) as their NN1-NN5 baseline. CPU, fast, well-understood.
StandardScaler in pipeline ensures features are standardized before NN.
Early stopping on an internal 10% time-ordered validation split avoids
overfit without leakage.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from .calibration import add_per_prediction_metrics


def train_mlp_walk_forward(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    feat_cols: list,
    params: dict,
    model_name: str = "MLP",
    fillna_value: float = 0.0,
    target_col: str = "target_5d",
) -> pd.DataFrame:
    rows = []
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel[feat_cols] = panel[feat_cols].fillna(fillna_value)

    for sr in splits.itertuples(index=False):
        train_mask = (panel["date"] >= sr.model_train_start) & (panel["date"] <= sr.model_train_end)
        train = panel[train_mask].dropna(subset=[target_col])
        if len(train) == 0: continue
        # time-order rows so MLPRegressor's internal validation_fraction
        # uses the most-recent rows as val (closer to honest walk-forward)
        train = train.sort_values("date")
        X_train = train[feat_cols].values
        y_train = train[target_col].values

        t0 = time.time()
        est = MLPRegressor(**params)
        model = Pipeline([("scaler", StandardScaler()), ("mlp", est)])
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
        nit = model.named_steps["mlp"].n_iter_
        print(f"  [fold {sr.fold_id}] train={len(train):,}  fit={fit_secs:.1f}s  iters={nit}")

    return add_per_prediction_metrics(pd.DataFrame(rows))


def train_mlp_walk_forward_hpo(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    feat_cols: list,
    param_grid: dict,
    cv_splits: int = 3,
    base_params: dict | None = None,
    model_name: str = "MLP",
    fillna_value: float = 0.0,
    target_col: str = "target_5d",
) -> pd.DataFrame:
    """Per-fold HPO: GridSearchCV(MLPRegressor) with TimeSeriesSplit."""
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
        mlp = MLPRegressor(random_state=42, early_stopping=True,
                            validation_fraction=0.1, n_iter_no_change=8, **base_params)
        pipe = Pipeline([("scaler", StandardScaler()), ("mlp", mlp)])
        grid = {f"mlp__{k}": v for k, v in param_grid.items()}
        gs = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=cv_splits),
                          scoring="neg_mean_squared_error", n_jobs=1, refit=True)
        gs.fit(X_train, y_train)
        model = gs.best_estimator_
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
        bp = {k.replace("mlp__",""): v for k,v in gs.best_params_.items()}
        print(f"  [fold {sr.fold_id}] train={len(train):,}  fit={fit_secs:.0f}s  best: {bp}")

    return add_per_prediction_metrics(pd.DataFrame(rows))
