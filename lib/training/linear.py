"""Linear models (Ridge, Lasso) walk-forward.

Critical: linear models with L1/L2 are SCALE-SENSITIVE — features must be
standardized (zero mean, unit variance) before fitting. We use sklearn Pipeline
[StandardScaler -> Ridge/Lasso] so the scaler is fit only on the training fold
(no leakage of view_build/test stats into the model).
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from .calibration import add_per_prediction_metrics


def train_linear_walk_forward(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    feat_cols: list,
    model_kind: str,                  # "ridge" or "lasso"
    params: dict,
    model_name: str,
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
        X_train = train[feat_cols].values
        y_train = train[target_col].values

        t0 = time.time()
        kind = model_kind.lower()
        if kind == "ridge":
            est = Ridge(**params)
        elif kind == "lasso":
            est = Lasso(**params)
        else:
            raise ValueError(f"unknown linear model: {model_kind}")
        # Pipeline ensures scaler is fit on train only and reused for view/test
        model = Pipeline([("scaler", StandardScaler()), ("lin", est)])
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

        # diagnostic for Lasso sparsity
        diag = ""
        if kind == "lasso":
            coef = model.named_steps["lin"].coef_
            n_nz = int(np.sum(np.abs(coef) > 1e-8))
            diag = f"  | nonzero: {n_nz}/{len(feat_cols)}"
        print(f"  [fold {sr.fold_id}] train={len(train):,}  fit={fit_secs:.2f}s{diag}")

    return add_per_prediction_metrics(pd.DataFrame(rows))


def train_linear_walk_forward_hpo(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    feat_cols: list,
    model_kind: str,                  # "ridge" or "lasso"
    alpha_grid: list,                 # list of alpha values to search
    base_params: dict,                # other (non-alpha) params, e.g. max_iter for Lasso
    model_name: str,
    cv_splits: int = 5,
    fillna_value: float = 0.0,
    target_col: str = "target_5d",
) -> pd.DataFrame:
    """Per-fold HPO: GridSearchCV(alphas) with TimeSeriesSplit on model_train.
    Selects best alpha per fold (no temporal leakage)."""
    rows = []
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel[feat_cols] = panel[feat_cols].fillna(fillna_value)
    kind = model_kind.lower()

    for sr in splits.itertuples(index=False):
        train_mask = (panel["date"] >= sr.model_train_start) & (panel["date"] <= sr.model_train_end)
        train = panel[train_mask].dropna(subset=[target_col]).sort_values("date")
        if len(train) == 0: continue
        X_train = train[feat_cols].values
        y_train = train[target_col].values

        t0 = time.time()
        est = Ridge(**base_params) if kind == "ridge" else Lasso(**base_params)
        pipe = Pipeline([("scaler", StandardScaler()), ("lin", est)])
        param_grid = {"lin__alpha": alpha_grid}
        gs = GridSearchCV(pipe, param_grid, cv=TimeSeriesSplit(n_splits=cv_splits),
                          scoring="neg_mean_squared_error", n_jobs=1, refit=True)
        gs.fit(X_train, y_train)
        model = gs.best_estimator_
        best_alpha = gs.best_params_["lin__alpha"]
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

        diag = ""
        if kind == "lasso":
            coef = model.named_steps["lin"].coef_
            n_nz = int(np.sum(np.abs(coef) > 1e-8))
            diag = f"  | nonzero: {n_nz}/{len(feat_cols)}"
        print(f"  [fold {sr.fold_id}] train={len(train):,}  fit={fit_secs:.1f}s  best_alpha={best_alpha:g}{diag}")

    return add_per_prediction_metrics(pd.DataFrame(rows))
