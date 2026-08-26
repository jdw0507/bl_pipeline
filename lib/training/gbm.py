"""GBM (LightGBM, CatBoost) walk-forward training."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from .calibration import add_per_prediction_metrics


def select_feature_columns(panel: pd.DataFrame, drop: list, target_col: str = "target_5d") -> list:
    excluded = {"date", "asset", target_col}
    feats = []
    for c in panel.columns:
        if c in excluded: continue
        if any(c == d or c.startswith(d) for d in drop): continue
        feats.append(c)
    return feats


def train_gbm_walk_forward(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    feat_cols: list,
    model_factory,
    model_name: str,
    fillna_value: float = 0.0,
    target_col: str = "target_5d",
) -> pd.DataFrame:
    """Fit one model per fold on model_train, predict on view_build + test."""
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
        model = model_factory()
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


def make_lightgbm_factory(params: dict):
    import lightgbm as lgb
    return lambda: lgb.LGBMRegressor(**params)


def make_catboost_factory(params: dict):
    from catboost import CatBoostRegressor
    return lambda: CatBoostRegressor(**params)
