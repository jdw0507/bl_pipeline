"""Ensemble trainers.

All ensemble methods take a list of (base_model_name, per_prediction parquet path)
and produce a new per-prediction DataFrame:
  - weighted average (equal, inv_nrmse, inv_mae, signacc_softmax, grid_optimal)
  - Ridge meta-learner (per (fold, asset) or global)

Used to build:
  Ens_3way_DL              = equal average of Transformer_L + PatchTST_L + TFT_L
  Ens_4way_DL_GBM          = equal average of 3 DL + LGB_CB_Ensemble
  Ens_3way_{equal, inv_nrmse, inv_mae, signacc_softmax, grid_optimal}  = weighting variants of 3-way DL
  Ens_3way_ridge_*         = Ridge meta-learner on 3-way DL
  Ens_6way_equal           = equal average of 3 DL + LSTM_L + CNN1D_L + MLP_L
  Ens_6way_ridge_*         = Ridge meta-learner on 6-way diverse DL
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from .calibration import add_per_prediction_metrics


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def merge_base_predictions(per_model_dfs: dict) -> pd.DataFrame:
    """Inner-join per-model DataFrames on (fold_id, evaluation_split, date, asset).
    Returns wide DF with columns: keys + y_true + y_pred_<name> for each base model."""
    keys = ["fold_id", "evaluation_split", "date", "asset"]
    names = list(per_model_dfs.keys())
    base = per_model_dfs[names[0]][keys + ["y_true", "y_pred"]].rename(columns={"y_pred": f"y_pred_{names[0]}"})
    for n in names[1:]:
        right = per_model_dfs[n][keys + ["y_pred"]].rename(columns={"y_pred": f"y_pred_{n}"})
        base = base.merge(right, on=keys, how="inner")
    base["date"] = pd.to_datetime(base["date"])
    return base


def view_build_per_asset_nrmse(df: pd.DataFrame) -> float:
    """Mean across assets of per-asset NRMSE on view_build."""
    v = df[(df["evaluation_split"] == "view_build")].dropna(subset=["y_true", "y_pred"]).copy()
    out = []
    for asset, g in v.groupby("asset"):
        r = float(g["y_true"].max() - g["y_true"].min())
        if r > 0:
            out.append(float(np.sqrt(((g["y_pred"] - g["y_true"]) ** 2).mean())) / r)
    return float(np.mean(out)) if out else float("nan")


def view_build_metrics_dict(df: pd.DataFrame) -> dict:
    v = df[(df["evaluation_split"] == "view_build")].dropna(subset=["y_true", "y_pred"]).copy()
    nrmse_list = []
    for asset, g in v.groupby("asset"):
        r = float(g["y_true"].max() - g["y_true"].min())
        if r > 0: nrmse_list.append(float(np.sqrt(((g["y_pred"] - g["y_true"]) ** 2).mean())) / r)
    mae = float((v["y_pred"] - v["y_true"]).abs().mean())
    sign_acc = float((np.sign(v["y_pred"]) == np.sign(v["y_true"])).mean())
    return {
        "nrmse":    float(np.mean(nrmse_list)) if nrmse_list else float("nan"),
        "mae":      mae,
        "sign_acc": sign_acc,
    }


# --------------------------------------------------------------------------
# weighted average ensembles
# --------------------------------------------------------------------------
def weighted_average_ensemble(per_model_dfs: dict, weights: dict, model_name: str) -> pd.DataFrame:
    """Per-row weighted combination of y_pred across base models."""
    keys = ["fold_id", "evaluation_split", "date", "asset"]
    names = list(per_model_dfs.keys())
    base = merge_base_predictions(per_model_dfs)

    w_sum = sum(weights[n] for n in names)
    norm = {n: weights[n] / w_sum for n in names}
    base["y_pred"] = sum(base[f"y_pred_{n}"] * norm[n] for n in names)
    base["model"] = model_name
    out = base[keys + ["y_pred", "y_true", "model"]]
    return add_per_prediction_metrics(out)


def compute_weighting_scheme(scheme: str, per_model_dfs: dict, base_models: list, temp: float = 50.0) -> dict:
    """Compute per-model weights from a scheme name."""
    if scheme == "equal":
        return {n: 1.0 / len(base_models) for n in base_models}
    if scheme in ("inv_nrmse", "inv_mae", "signacc_softmax"):
        metrics = {n: view_build_metrics_dict(per_model_dfs[n]) for n in base_models}
        if scheme == "inv_nrmse":
            raw = {n: 1.0 / max(metrics[n]["nrmse"], 1e-6) for n in base_models}
        elif scheme == "inv_mae":
            raw = {n: 1.0 / max(metrics[n]["mae"], 1e-6) for n in base_models}
        else:  # signacc_softmax
            sa = np.array([metrics[n]["sign_acc"] for n in base_models])
            exp_sa = np.exp(temp * (sa - sa.max()))
            raw = {n: float(v) for n, v in zip(base_models, exp_sa)}
        s = sum(raw.values())
        return {n: v / s for n, v in raw.items()}
    raise ValueError(f"unknown scheme: {scheme}")


def grid_search_weights_3way(per_model_dfs: dict, base_models: list, n_grid: int = 10
                              ) -> tuple[dict, float]:
    """11-point simplex grid for 3 models: pick weights minimizing view_build NRMSE."""
    if len(base_models) != 3:
        raise ValueError("grid_search_weights_3way only supports 3-model ensembles")
    merged = merge_base_predictions(per_model_dfs)
    mv = merged[merged["evaluation_split"] == "view_build"].dropna(
        subset=["y_true"] + [f"y_pred_{n}" for n in base_models]
    ).copy()

    best_score = float("inf"); best_w = None
    n0 = base_models[0]; n1 = base_models[1]; n2 = base_models[2]
    for i in range(n_grid + 1):
        for j in range(n_grid + 1 - i):
            k = n_grid - i - j
            if k < 0: continue
            w0, w1, w2 = i / n_grid, j / n_grid, k / n_grid
            y_ens = w0 * mv[f"y_pred_{n0}"] + w1 * mv[f"y_pred_{n1}"] + w2 * mv[f"y_pred_{n2}"]
            err = y_ens - mv["y_true"]
            mv["sq"] = err ** 2
            nrmse_list = []
            for asset, g in mv.groupby("asset"):
                r = float(g["y_true"].max() - g["y_true"].min())
                if r > 0:
                    nrmse_list.append(float(np.sqrt(g["sq"].mean())) / r)
            score = float(np.mean(nrmse_list)) if nrmse_list else float("inf")
            if score < best_score:
                best_score = score; best_w = (w0, w1, w2)
    return {n: w for n, w in zip(base_models, best_w)}, best_score


# --------------------------------------------------------------------------
# Ridge meta-learner ensembles
# --------------------------------------------------------------------------
def ridge_meta_per_asset(per_model_dfs: dict, alpha: float, model_name: str,
                          min_view_obs: int = 30) -> pd.DataFrame:
    """For each (fold_id, asset), fit Ridge meta on view_build over base y_preds."""
    merged = merge_base_predictions(per_model_dfs)
    names = list(per_model_dfs.keys())
    feat_cols = [f"y_pred_{n}" for n in names]
    out_rows = []
    for (fid, asset), g in merged.groupby(["fold_id", "asset"]):
        view = g[(g["evaluation_split"] == "view_build")].dropna(subset=feat_cols + ["y_true"])
        if len(view) < min_view_obs: continue
        r = Ridge(alpha=alpha, fit_intercept=True)
        r.fit(view[feat_cols].values, view["y_true"].values)
        for split_name in ("view_build", "test"):
            sub = g[g["evaluation_split"] == split_name].dropna(subset=feat_cols)
            if len(sub) == 0: continue
            y_pred = r.predict(sub[feat_cols].values)
            df = pd.DataFrame({
                "date": sub["date"].values, "asset": asset,
                "y_pred": y_pred, "y_true": sub["y_true"].values,
                "fold_id": int(fid), "evaluation_split": split_name,
                "model": model_name,
            })
            out_rows.append(df)
    out = pd.concat(out_rows, ignore_index=True)
    return add_per_prediction_metrics(out)


def ridge_meta_global(per_model_dfs: dict, alpha: float, model_name: str,
                       min_view_obs: int = 100) -> pd.DataFrame:
    """Per fold (pooled across all assets), fit Ridge meta on view_build."""
    merged = merge_base_predictions(per_model_dfs)
    names = list(per_model_dfs.keys())
    feat_cols = [f"y_pred_{n}" for n in names]
    out_rows = []
    for fid, g in merged.groupby("fold_id"):
        view = g[(g["evaluation_split"] == "view_build")].dropna(subset=feat_cols + ["y_true"])
        if len(view) < min_view_obs: continue
        r = Ridge(alpha=alpha, fit_intercept=True)
        r.fit(view[feat_cols].values, view["y_true"].values)
        for split_name in ("view_build", "test"):
            sub = g[g["evaluation_split"] == split_name].dropna(subset=feat_cols)
            if len(sub) == 0: continue
            y_pred = r.predict(sub[feat_cols].values)
            df = pd.DataFrame({
                "date": sub["date"].values, "asset": sub["asset"].values,
                "y_pred": y_pred, "y_true": sub["y_true"].values,
                "fold_id": int(fid), "evaluation_split": split_name,
                "model": model_name,
            })
            out_rows.append(df)
    out = pd.concat(out_rows, ignore_index=True)
    return add_per_prediction_metrics(out)
