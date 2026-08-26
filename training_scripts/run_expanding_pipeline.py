from __future__ import annotations

"""
new_try/run_expanding_pipeline.py
=================================
Expanding-window (cumulative) walk-forward with the LGB+CB ensemble champion.

Each fold starts at the SAME beginning of the dataset — the train window
grows over time, mirroring how a real-world model would be retrained with
more data each cycle.

Config (Option A from the discussion):
  initial_train = 2520 (10y)
  view_build    = 252  (1y)
  test_size     = 84   (~4 months, non-overlapping)
  step          = 84   (= test, so tests don't overlap)
  → 5 folds, each later fold trains on more data

Fold 0: train 10.0y, test [2022-04 ~ 2022-08]
Fold 1: train 10.3y, test [2022-08 ~ 2022-12]
Fold 2: train 10.7y, test [2022-12 ~ 2023-05]
Fold 3: train 11.0y, test [2023-05 ~ 2023-09]
Fold 4: train 11.3y, test [2023-09 ~ 2024-01]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS.parent))
sys.path.insert(0, str(THIS))

from src.data.csv_adapter import (
    load_final_clean_result, build_asset_panel,
    get_feature_columns, make_model_matrices,
)
from src.data.splitters import slice_by_split, prepare_trading_index
from src.forecasting.ml.lightgbm import LightGBMForecaster

from lgbm_predict import add_derived_features
from lgbm_feature_ablation import FEATURE_GROUPS, filter_features
from _bl_runner import run_bl


DATASET_PATH    = "bl_v3_dataset.csv"
TARGET_COL      = "target_5d"
HORIZONS        = [1, 2, 3, 4, 5]
EXCLUDE_GROUPS  = ["raw_macro", "mcap_weight", "conditional", "tech_ind",
                   "dpo", "log_ret", "ret_skew", "px_ma"]
HPO_LGB_PATH    = Path("outputs/lgbm_methodology/m2_hpo_per_horizon_params.json")
HPO_CB_PATH     = Path("outputs/main_predict_tuned/main_predict_tuned_5d_no_cs_tuned_params.json")

INITIAL_TRAIN_DAYS = 2520    # 10y starting train
VIEW_BUILD_DAYS    = 252     # 1y
TEST_DAYS          = 84      # 4 months, non-overlapping
STEP_DAYS          = 84      # = test_days so each fold's test doesn't overlap

OUT_DIR = THIS / "outputs" / "expanding" / "optA_5fold_test84"


def build_expanding_walk_forward_splits(data, initial_train_days, view_build_days,
                                         test_days, step_days, date_col="date"):
    """
    Expanding-window walk-forward. train_start fixed at day 0; train_end grows.

    Returns DataFrame with same schema as build_nested_walk_forward_splits
    so slice_by_split + run_static_bl_view_strategies work unchanged.
    """
    idx = prepare_trading_index(data, date_col=date_col)
    n   = len(idx)
    rows = []
    fold_id = 0
    train_end_pos = initial_train_days     # first fold's train spans [0, initial_train_days)

    while True:
        view_start_pos = train_end_pos
        view_end_pos   = view_start_pos + view_build_days - 1
        test_start_pos = view_end_pos + 1
        test_end_pos   = test_start_pos + test_days - 1
        if test_end_pos >= n:
            break
        rows.append({
            "fold_id":            fold_id,
            "model_train_start":  idx[0],
            "model_train_end":    idx[train_end_pos - 1],
            "view_start":         idx[view_start_pos],
            "view_end":           idx[view_end_pos],
            "test_start":         idx[test_start_pos],
            "test_end":           idx[test_end_pos],
            "n_model_train":      train_end_pos,
            "n_view_build":       view_build_days,
            "n_test":             test_days,
        })
        fold_id += 1
        train_end_pos += step_days
    if not rows:
        raise ValueError("No expanding folds fit the data length.")
    return pd.DataFrame(rows)


def add_multi_horizon_targets(panel):
    parts = []
    for _, g in panel.groupby("asset"):
        g = g.sort_values("date").copy()
        if "close" not in g.columns: parts.append(g); continue
        px = g["close"].astype(float)
        for k in [1, 2, 3, 4]:
            g[f"target_{k}d"] = px.shift(-k) / px - 1.0
        parts.append(g)
    return (pd.concat(parts, ignore_index=True)
              .sort_values(["asset", "date"]).reset_index(drop=True))


def per_asset_lgb_fit_predict(train_panel, eval_panels, target_col, features, params):
    assets = sorted(train_panel["asset"].unique())
    out = {k: [] for k in eval_panels}
    for asset in assets:
        train_a = train_panel[train_panel["asset"] == asset].dropna(subset=[target_col])
        if len(train_a) < 50: continue
        X_tr, y_tr, m_tr = make_model_matrices(train_a, target_col=target_col, feature_cols=features)
        try:
            mdl = LightGBMForecaster(target_column=target_col, horizon_days=5,
                                       periods_per_year=252, **params)
            mdl.fit(X_tr, y_tr, m_tr)
        except Exception as e:
            print(f"      [LGB fit fail] {asset}: {e}"); continue
        for sp, ep in eval_panels.items():
            eval_a = ep[ep["asset"] == asset]
            if len(eval_a) == 0: continue
            X_e, y_e, m_e = make_model_matrices(eval_a, target_col=target_col, feature_cols=features)
            try:
                pred = np.asarray(mdl.predict(X_e, m_e)).reshape(-1)
            except Exception as e:
                print(f"      [LGB predict fail] {asset}/{sp}: {e}"); continue
            out[sp].append(pd.DataFrame({"date": m_e["date"].values, "asset": asset,
                                          "y_pred": pred, "y_true": y_e.values}))
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in out.items()}


def per_asset_cb_fit_predict(train_panel, eval_panels, target_col, features, params):
    assets = sorted(train_panel["asset"].unique())
    out = {k: [] for k in eval_panels}
    for asset in assets:
        train_a = train_panel[train_panel["asset"] == asset].dropna(subset=[target_col])
        if len(train_a) < 50: continue
        X_tr = train_a[features].copy()
        y_tr = train_a[target_col].values
        medians = X_tr.median(numeric_only=True)
        X_tr = X_tr.fillna(medians).fillna(0.0).values
        try:
            mdl = CatBoostRegressor(verbose=0, random_seed=42, **params)
            mdl.fit(X_tr, y_tr)
        except Exception as e:
            print(f"      [CB fit fail] {asset}: {e}"); continue
        for sp, ep in eval_panels.items():
            eval_a = ep[ep["asset"] == asset]
            if len(eval_a) == 0: continue
            X_e = eval_a[features].copy().fillna(medians).fillna(0.0).values
            try:
                pred = mdl.predict(X_e)
            except Exception as e:
                print(f"      [CB predict fail] {asset}/{sp}: {e}"); continue
            out[sp].append(pd.DataFrame({"date": eval_a["date"].values, "asset": asset,
                                          "y_pred": pred, "y_true": eval_a[target_col].values}))
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in out.items()}


def run_stacking(panel, splits, features, model_kind, hpo_params, label):
    print(f"\n  >>> {label} stacking (model={model_kind})")
    assets = sorted(panel["asset"].unique())
    all_rows = []
    t_start = time.time()
    for fi, sr in enumerate(splits.itertuples(index=False), start=1):
        parts = slice_by_split(panel, pd.Series(sr._asdict()), date_col="date")
        train_panel = parts["model_train"]
        view_panel  = parts["view_build"]
        test_panel  = parts["test"]
        t0 = time.time()

        base_view, base_test = {}, {}
        for h in HORIZONS:
            tgt = TARGET_COL if h == 5 else f"target_{h}d"
            h_params = hpo_params.get(str(h), hpo_params.get(5, {}))
            if model_kind == "lgb":
                outs = per_asset_lgb_fit_predict(train_panel,
                    {"view_build": view_panel, "test": test_panel}, tgt, features, h_params)
            else:
                outs = per_asset_cb_fit_predict(train_panel,
                    {"view_build": view_panel, "test": test_panel}, tgt, features, h_params)
            for sp, df_p in outs.items():
                if df_p.empty: continue
                df_p = df_p[["date", "asset", "y_pred"]].rename(columns={"y_pred": f"y_pred_h{h}"})
                (base_view if sp == "view_build" else base_test)[h] = df_p

        def merge_base(d):
            ks = sorted(d.keys())
            o = d[ks[0]]
            for k in ks[1:]:
                o = o.merge(d[k], on=["date", "asset"], how="inner")
            return o
        view_base = merge_base(base_view).merge(
            panel[["date", "asset", TARGET_COL]], on=["date", "asset"], how="left")
        test_base = merge_base(base_test).merge(
            panel[["date", "asset", TARGET_COL]], on=["date", "asset"], how="left")
        feat_cols = [f"y_pred_h{h}" for h in HORIZONS]

        for split_name, df_meta in [("view_build", view_base), ("test", test_base)]:
            for asset in assets:
                view_a = view_base[view_base["asset"] == asset].dropna(subset=feat_cols + [TARGET_COL])
                eval_a = df_meta[df_meta["asset"] == asset].dropna(subset=feat_cols)
                if len(view_a) < 30 or len(eval_a) == 0: continue
                ridge = Ridge(alpha=1.0, fit_intercept=True)
                ridge.fit(view_a[feat_cols].values, view_a[TARGET_COL].values)
                y_pred = ridge.predict(eval_a[feat_cols].values)
                df_pred = pd.DataFrame({
                    "date":   eval_a["date"].values, "asset":  asset,
                    "y_pred": y_pred, "y_true": eval_a[TARGET_COL].values,
                })
                df_pred["model"]        = "LightGBM" if model_kind == "lgb" else "CatBoost"
                df_pred["valid_pair"]   = df_pred["y_true"].notna() & df_pred["y_pred"].notna()
                df_pred["error"]        = np.where(df_pred["valid_pair"], df_pred["y_pred"] - df_pred["y_true"], np.nan)
                df_pred["abs_error"]    = np.where(df_pred["valid_pair"], np.abs(df_pred["error"]), np.nan)
                df_pred["sq_error"]     = np.where(df_pred["valid_pair"], df_pred["error"] ** 2, np.nan)
                df_pred["true_sign"]    = np.where(df_pred["valid_pair"], np.sign(df_pred["y_true"]), np.nan)
                df_pred["pred_sign"]    = np.where(df_pred["valid_pair"], np.sign(df_pred["y_pred"]), np.nan)
                df_pred["correct_sign"] = np.where(df_pred["valid_pair"], df_pred["true_sign"] == df_pred["pred_sign"], np.nan)
                df_pred["fold_id"]          = sr.fold_id
                df_pred["evaluation_split"] = split_name
                all_rows.append(df_pred)
        print(f"      fold {fi}/{len(splits)} done ({(time.time()-t0)/60:.1f} min, "
              f"total {(time.time()-t_start)/60:.1f} min)")
    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


def make_ensemble(lgb_pred, cb_pred):
    keys = ["date", "asset", "fold_id", "evaluation_split"]
    a = lgb_pred[keys + ["y_pred", "y_true"]].rename(columns={"y_pred": "y_pred_a"})
    b = cb_pred[keys + ["y_pred"]].rename(columns={"y_pred": "y_pred_b"})
    m = a.merge(b, on=keys, how="inner")
    m["y_pred"] = 0.5 * m["y_pred_a"] + 0.5 * m["y_pred_b"]
    m["model"] = "Ens_LGB_CB"
    m["valid_pair"]   = m["y_true"].notna() & m["y_pred"].notna()
    m["error"]        = np.where(m["valid_pair"], m["y_pred"] - m["y_true"], np.nan)
    m["abs_error"]    = np.where(m["valid_pair"], np.abs(m["error"]), np.nan)
    m["sq_error"]     = np.where(m["valid_pair"], m["error"] ** 2, np.nan)
    m["true_sign"]    = np.where(m["valid_pair"], np.sign(m["y_true"]), np.nan)
    m["pred_sign"]    = np.where(m["valid_pair"], np.sign(m["y_pred"]), np.nan)
    m["correct_sign"] = np.where(m["valid_pair"], m["true_sign"] == m["pred_sign"], np.nan)
    return m.drop(columns=["y_pred_a", "y_pred_b"])


def quick_metrics(per_pred, name):
    test = per_pred[(per_pred["evaluation_split"] == "test") & per_pred["valid_pair"].fillna(False)]
    if test.empty:
        print(f"    [{name}] no valid test predictions"); return
    nrmse = []
    for asset, g in test.groupby("asset"):
        r = float(g["y_true"].max() - g["y_true"].min())
        if r > 0: nrmse.append(float(np.sqrt(g["sq_error"].mean())) / r)
    print(f"    [{name}] NRMSE={np.mean(nrmse):.4f}, MAE={test['abs_error'].mean():.4f}, "
          f"sign_acc={test['correct_sign'].mean():.4f}, n_rows={len(test)}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    print("=" * 80)
    print("=== Expanding-window pipeline (initial 10y train, 5 folds, test=4mo) ===")
    print("=" * 80)

    raw = load_final_clean_result(DATASET_PATH, date_col="Date")
    panel = build_asset_panel(
        raw, target_prefix="Return_5d_", target_name=TARGET_COL,
        include_shared=True, include_close=True, dropna_target=True,
    )
    panel = add_derived_features(panel)
    panel = add_multi_horizon_targets(panel)
    panel = panel.drop(columns=[c for c in ["close", "MarketCap_USD"] if c in panel.columns])

    all_features = get_feature_columns(panel, target_col=TARGET_COL, exclude_target_like=True)
    extras = [c for c in [f"target_{k}d" for k in [1, 2, 3, 4]] if c in all_features]
    all_features = [c for c in all_features if c not in extras]
    features_18 = filter_features(all_features, EXCLUDE_GROUPS)
    print(f"  features (18): {len(features_18)}")

    splits = build_expanding_walk_forward_splits(
        panel, INITIAL_TRAIN_DAYS, VIEW_BUILD_DAYS, TEST_DAYS, STEP_DAYS, date_col="date",
    )
    print(f"\n[INFO] expanding splits: {len(splits)} folds")
    print(splits[["fold_id", "model_train_start", "model_train_end",
                  "view_start", "view_end", "test_start", "test_end", "n_model_train"]].to_string(index=False))

    with open(HPO_LGB_PATH) as f:
        hpo_lgb = json.load(f)
    with open(HPO_CB_PATH) as f:
        tuned_all = json.load(f)
    cb_base = {k: v for k, v in tuned_all["CatBoost"].items() if not k.startswith("_")}
    hpo_cb = {str(h): cb_base for h in HORIZONS}

    # LGB stacking
    lgb_parq = OUT_DIR / "per_prediction_lgb.parquet"
    if lgb_parq.exists():
        lgb_pred = pd.read_parquet(lgb_parq); print(f"\n[SKIP] LGB cached")
    else:
        print(f"\n[INFO] LGB stacking...")
        t0 = time.time()
        lgb_pred = run_stacking(panel, splits, features_18, "lgb", hpo_lgb, "LGB")
        print(f"  done in {(time.time()-t0)/60:.1f} min")
        lgb_pred.to_parquet(lgb_parq, index=False)
    quick_metrics(lgb_pred, "LGB")

    # CB stacking
    cb_parq = OUT_DIR / "per_prediction_cb.parquet"
    if cb_parq.exists():
        cb_pred = pd.read_parquet(cb_parq); print(f"\n[SKIP] CB cached")
    else:
        print(f"\n[INFO] CB stacking...")
        t0 = time.time()
        cb_pred = run_stacking(panel, splits, features_18, "cb", hpo_cb, "CB")
        print(f"  done in {(time.time()-t0)/60:.1f} min")
        cb_pred.to_parquet(cb_parq, index=False)
    quick_metrics(cb_pred, "CB")

    # Ensemble
    ens_parq = OUT_DIR / "per_prediction_ens.parquet"
    if ens_parq.exists():
        ens_pred = pd.read_parquet(ens_parq)
    else:
        ens_pred = make_ensemble(lgb_pred, cb_pred)
        ens_pred.to_parquet(ens_parq, index=False)
    quick_metrics(ens_pred, "ENS")

    # BL backtest with expanding splits
    print(f"\n[INFO] BL backtest (Dyn_assetIC + bound 0.10, expanding splits)...")
    agg = run_bl(
        per_pred_path=ens_parq, output_dir=OUT_DIR, run_name="expanding_5fold_optA",
        horizon_days=5, rebalance_every_n_days=5,
        splits_override=splits,
    )

    print("\n" + "=" * 100)
    print("=== EXPANDING 5-FOLD (Option A, test=84) — BL leaderboard ===")
    print("=" * 100)
    cols = ["strategy", "mean_sharpe_ratio", "mean_total_return",
            "mean_annualized_volatility", "mean_max_drawdown",
            "win_vs_benchmark_sharpe", "win_vs_benchmark_return"]
    cols = [c for c in cols if c in agg.columns]
    print(agg[cols].round(4).to_string(index=False))

    print(f"\n[INFO] Total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
