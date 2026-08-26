"""Optuna HPO for LightGBM (per-horizon, on fold 0's model_train period).

Uses TimeSeriesSplit on fold 0's training data — strictly past data, so no
view_build / test leakage. The selected hyperparameters are saved to JSON
and applied across all folds for that horizon.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def hpo_lightgbm_on_fold0(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    feat_cols: list,
    target_col: str,
    n_trials: int = 30,
    cv_splits: int = 5,
    seed: int = 42,
    fillna_value: float = 0.0,
) -> dict:
    """Run Optuna HPO on fold 0's model_train. Returns best LightGBM params."""
    import lightgbm as lgb

    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel[feat_cols] = panel[feat_cols].fillna(fillna_value)
    fold0 = splits.iloc[0]
    train_mask = (panel["date"] >= fold0.model_train_start) & (panel["date"] <= fold0.model_train_end)
    train = panel[train_mask].dropna(subset=[target_col]).sort_values("date")
    X = train[feat_cols].values; y = train[target_col].values
    print(f"[hpo lgbm] fold 0 train rows: {len(X):,}  trials: {n_trials}")

    splits_tss = list(TimeSeriesSplit(n_splits=cv_splits).split(X))

    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 200, 1500),
            "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 16, 256, log=True),
            "max_depth":         trial.suggest_int("max_depth", 3, 16),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": seed, "verbose": -1, "n_jobs": -1,
        }
        scores = []
        for tr_idx, va_idx in splits_tss:
            m = lgb.LGBMRegressor(**params)
            m.fit(X[tr_idx], y[tr_idx])
            scores.append(mean_squared_error(y[va_idx], m.predict(X[va_idx])))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best["random_state"] = seed; best["verbose"] = -1; best["n_jobs"] = -1
    print(f"[hpo lgbm] best CV MSE = {study.best_value:.6e}")
    print(f"[hpo lgbm] best params: {best}")
    return best
