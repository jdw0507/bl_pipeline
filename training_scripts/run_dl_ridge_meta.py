from __future__ import annotations

"""
new_try/run_dl_ridge_meta.py
============================
Ridge meta-learner ensemble for the 3-way DL champion
(Transformer_L + PatchTST_L + TFT_L), mirroring the M2-stacking pattern.

For each (fold, asset) in view_build:
    Ridge.fit(X=[y_T_L, y_P_L, y_TFT_L], y=y_true)
Then apply to test predictions to produce y_pred_meta.

Variants tested:
  1. ridge_per_asset_a1  : Ridge per (fold, asset), alpha=1.0
  2. ridge_per_asset_a10 : Ridge per (fold, asset), alpha=10.0 (more reg)
  3. ridge_global_a1     : Ridge per fold across all assets, alpha=1.0
  4. (control) equal     : already saved (1/3 each)

Output: new_try/outputs/expanding/weighting_ridge/
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS.parent))
sys.path.insert(0, str(THIS))

from _bl_runner import run_bl
from run_expanding_pipeline import build_expanding_walk_forward_splits, quick_metrics
from src.data.csv_adapter import load_final_clean_result, build_asset_panel


MODELS = [
    ("Transformer_L", THIS / "outputs" / "expanding" / "transformer_l_5fold" / "per_prediction.parquet"),
    ("PatchTST_L",    THIS / "outputs" / "expanding" / "patchtst_l_5fold"    / "per_prediction.parquet"),
    ("TFT_L",         THIS / "outputs" / "expanding" / "tft_l_5fold"         / "per_prediction.parquet"),
]
OUT_BASE = THIS / "outputs" / "expanding" / "weighting_ridge"

INITIAL_TRAIN_DAYS = 2520
VIEW_BUILD_DAYS    = 252
TEST_DAYS          = 84
STEP_DAYS          = 84


def merge_predictions(parqs: list[Path]) -> pd.DataFrame:
    keys = ["date", "asset", "fold_id", "evaluation_split"]
    dfs = [pd.read_parquet(p) for p in parqs]
    for d in dfs: d["date"] = pd.to_datetime(d["date"])
    m = dfs[0][keys + ["y_pred", "y_true"]].rename(columns={"y_pred": "y0"})
    for i, d in enumerate(dfs[1:], start=1):
        m = m.merge(d[keys + ["y_pred"]].rename(columns={"y_pred": f"y{i}"}), on=keys, how="inner")
    return m


def ridge_per_asset_ensemble(merged: pd.DataFrame, alpha: float, n_models: int, name: str
                              ) -> tuple[pd.DataFrame, list[dict]]:
    """Per-(fold, asset) Ridge meta on view_build."""
    feat_cols = [f"y{i}" for i in range(n_models)]
    out_rows, weight_records = [], []
    for (fid, asset), g in merged.groupby(["fold_id", "asset"]):
        view = g[(g["evaluation_split"] == "view_build")].dropna(subset=feat_cols + ["y_true"])
        if len(view) < 30: continue
        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(view[feat_cols].values, view["y_true"].values)
        weight_records.append({"fold_id": int(fid), "asset": asset,
                                "intercept": float(ridge.intercept_),
                                **{f"w_{i}": float(ridge.coef_[i]) for i in range(n_models)}})
        for split_name in ("view_build", "test"):
            sub = g[g["evaluation_split"] == split_name].dropna(subset=feat_cols)
            if len(sub) == 0: continue
            y_pred = ridge.predict(sub[feat_cols].values)
            df = pd.DataFrame({
                "date": sub["date"].values, "asset": asset,
                "y_pred": y_pred, "y_true": sub["y_true"].values,
            })
            df["fold_id"] = fid; df["evaluation_split"] = split_name
            out_rows.append(df)
    out = pd.concat(out_rows, ignore_index=True)
    out["model"] = name
    out["valid_pair"]   = out["y_true"].notna() & out["y_pred"].notna()
    out["error"]        = np.where(out["valid_pair"], out["y_pred"] - out["y_true"], np.nan)
    out["abs_error"]    = np.where(out["valid_pair"], np.abs(out["error"]), np.nan)
    out["sq_error"]     = np.where(out["valid_pair"], out["error"] ** 2, np.nan)
    out["true_sign"]    = np.where(out["valid_pair"], np.sign(out["y_true"]), np.nan)
    out["pred_sign"]    = np.where(out["valid_pair"], np.sign(out["y_pred"]), np.nan)
    out["correct_sign"] = np.where(out["valid_pair"], out["true_sign"] == out["pred_sign"], np.nan)
    return out, weight_records


def ridge_global_ensemble(merged: pd.DataFrame, alpha: float, n_models: int, name: str
                          ) -> tuple[pd.DataFrame, list[dict]]:
    """Per-fold Ridge meta across ALL assets pooled."""
    feat_cols = [f"y{i}" for i in range(n_models)]
    out_rows, weight_records = [], []
    for fid, g in merged.groupby("fold_id"):
        view = g[(g["evaluation_split"] == "view_build")].dropna(subset=feat_cols + ["y_true"])
        if len(view) < 100: continue
        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(view[feat_cols].values, view["y_true"].values)
        weight_records.append({"fold_id": int(fid),
                                "intercept": float(ridge.intercept_),
                                **{f"w_{i}": float(ridge.coef_[i]) for i in range(n_models)}})
        for split_name in ("view_build", "test"):
            sub = g[g["evaluation_split"] == split_name].dropna(subset=feat_cols)
            if len(sub) == 0: continue
            y_pred = ridge.predict(sub[feat_cols].values)
            df = pd.DataFrame({
                "date": sub["date"].values, "asset": sub["asset"].values,
                "y_pred": y_pred, "y_true": sub["y_true"].values,
            })
            df["fold_id"] = fid; df["evaluation_split"] = split_name
            out_rows.append(df)
    out = pd.concat(out_rows, ignore_index=True)
    out["model"] = name
    out["valid_pair"]   = out["y_true"].notna() & out["y_pred"].notna()
    out["error"]        = np.where(out["valid_pair"], out["y_pred"] - out["y_true"], np.nan)
    out["abs_error"]    = np.where(out["valid_pair"], np.abs(out["error"]), np.nan)
    out["sq_error"]     = np.where(out["valid_pair"], out["error"] ** 2, np.nan)
    out["true_sign"]    = np.where(out["valid_pair"], np.sign(out["y_true"]), np.nan)
    out["pred_sign"]    = np.where(out["valid_pair"], np.sign(out["y_pred"]), np.nan)
    out["correct_sign"] = np.where(out["valid_pair"], out["true_sign"] == out["pred_sign"], np.nan)
    return out, weight_records


def main():
    t_total = time.time()
    OUT_BASE.mkdir(parents=True, exist_ok=True)

    # Splits for BL
    raw = load_final_clean_result("bl_v3_dataset.csv", date_col="Date")
    panel = build_asset_panel(raw, target_prefix="Return_5d_", target_name="target_5d",
                               include_shared=False, include_close=False, dropna_target=True)
    splits = build_expanding_walk_forward_splits(
        panel, INITIAL_TRAIN_DAYS, VIEW_BUILD_DAYS, TEST_DAYS, STEP_DAYS, date_col="date",
    )

    parqs = [p for _, p in MODELS]
    merged = merge_predictions(parqs)
    n_models = len(MODELS)
    print(f"[INFO] merged predictions: {len(merged)} rows, {n_models} model columns")

    schemes = [
        ("ridge_per_asset_a1",  lambda m: ridge_per_asset_ensemble(m, alpha=1.0,  n_models=n_models, name="ridge_per_asset_a1")),
        ("ridge_per_asset_a10", lambda m: ridge_per_asset_ensemble(m, alpha=10.0, n_models=n_models, name="ridge_per_asset_a10")),
        ("ridge_global_a1",     lambda m: ridge_global_ensemble(m, alpha=1.0,    n_models=n_models, name="ridge_global_a1")),
    ]

    summaries = []
    for sc, fn in schemes:
        print(f"\n--- Scheme: {sc} ---")
        out_dir = OUT_BASE / sc
        out_dir.mkdir(parents=True, exist_ok=True)
        parq = out_dir / "per_prediction.parquet"
        if parq.exists():
            ens = pd.read_parquet(parq)
        else:
            ens, weight_records = fn(merged)
            ens.to_parquet(parq, index=False)
            pd.DataFrame(weight_records).to_csv(out_dir / "weights.csv", index=False)
            # show summary of weights
            wdf = pd.DataFrame(weight_records)
            print(f"  learned weights summary ({sc}):")
            wcols = [c for c in wdf.columns if c.startswith("w_") or c == "intercept"]
            print(wdf[wcols].describe().round(4).to_string())
        quick_metrics(ens, sc)

        agg = run_bl(per_pred_path=parq, output_dir=out_dir, run_name=f"ens_{sc}",
                      horizon_days=5, rebalance_every_n_days=5, splits_override=splits)
        agg["scheme"] = sc
        summaries.append(agg)

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(OUT_BASE / "ridge_compare.csv", index=False)

    print("\n" + "=" * 100)
    print("=== Ridge meta-learner — BL leaderboard (Dyn_assetIC only) ===")
    print("=" * 100)
    view_only = combined[combined["strategy"].str.startswith("Dyn_assetIC")].copy()
    view_only = view_only.sort_values("mean_sharpe_ratio", ascending=False)
    cols = ["scheme", "strategy", "mean_sharpe_ratio", "mean_total_return",
            "mean_annualized_volatility", "mean_max_drawdown"]
    cols = [c for c in cols if c in view_only.columns]
    print(view_only[cols].round(4).to_string(index=False))
    print(f"\n[INFO] total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
