"""Shared per-(fold, asset) Ridge calibration on view_build."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def add_per_prediction_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["valid_pair"]   = df["y_true"].notna() & df["y_pred"].notna()
    df["error"]        = np.where(df["valid_pair"], df["y_pred"] - df["y_true"], np.nan)
    df["abs_error"]    = np.where(df["valid_pair"], np.abs(df["error"]), np.nan)
    df["sq_error"]     = np.where(df["valid_pair"], df["error"] ** 2, np.nan)
    df["true_sign"]    = np.where(df["valid_pair"], np.sign(df["y_true"]), np.nan)
    df["pred_sign"]    = np.where(df["valid_pair"], np.sign(df["y_pred"]), np.nan)
    df["correct_sign"] = np.where(df["valid_pair"], df["true_sign"] == df["pred_sign"], np.nan)
    return df


def ridge_calibrate_per_fold_asset(df: pd.DataFrame, alpha: float = 1.0,
                                     min_view_obs: int = 30, horizon_days: int = 0) -> pd.DataFrame:
    """For each (fold_id, asset), fit Ridge(y_true ~ a*y_pred + b) on view_build
    and apply to all rows. Corrects covariate-shift mean bias.

    No-look-ahead: if horizon_days > 0, exclude the last `horizon_days` rows of
    each per-(fold, asset) view_build slice — those rows' target_<H>d would
    require prices observed AFTER view_build_end (i.e., into the test period).
    """
    out = df.copy()
    out["_cal"] = np.nan
    for (fid, asset), g in out.groupby(["fold_id", "asset"]):
        view = g[(g["evaluation_split"] == "view_build") & g["y_pred"].notna() & g["y_true"].notna()].copy()
        if horizon_days > 0 and len(view) > horizon_days:
            view = view.sort_values("date").iloc[:-horizon_days]
        if len(view) < min_view_obs:
            mask = (out["fold_id"] == fid) & (out["asset"] == asset)
            out.loc[mask, "_cal"] = out.loc[mask, "y_pred"]
            continue
        r = Ridge(alpha=alpha, fit_intercept=True)
        r.fit(view["y_pred"].values.reshape(-1, 1), view["y_true"].values)
        mask = (out["fold_id"] == fid) & (out["asset"] == asset) & out["y_pred"].notna()
        out.loc[mask, "_cal"] = r.predict(out.loc[mask, "y_pred"].values.reshape(-1, 1))
    out["y_pred"] = out["_cal"]
    out = out.drop(columns=["_cal"])
    # drop existing metric cols then re-add
    drop_cols = ["valid_pair", "error", "abs_error", "sq_error",
                 "true_sign", "pred_sign", "correct_sign"]
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])
    return add_per_prediction_metrics(out)
