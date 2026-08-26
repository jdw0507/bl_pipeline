from __future__ import annotations

"""
new_try/run_5fold_pipeline.py
=============================
Run two 5-fold walk-forward configurations end-to-end:

  Option A: train=2016, view=252, test=756, step=63   (train doubled, test unchanged)
  Option C: train=2520, view=252, test=252, step=63   (train 2.5x, test shrunk)

For each: LGB stacking (h=1..5) + CatBoost stacking → 50/50 ensemble →
Dyn_assetIC + bound 0.10 BL backtest, plus NoView baseline.

Output: new_try/outputs/5fold/{optA, optC}/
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
from src.data.splitters import build_nested_walk_forward_splits, slice_by_split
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
OUT_BASE        = THIS / "outputs" / "5fold"


def add_multi_horizon_targets(panel: pd.DataFrame) -> pd.DataFrame:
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
            out[sp].append(pd.DataFrame({
                "date": m_e["date"].values, "asset": asset,
                "y_pred": pred, "y_true": y_e.values,
            }))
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
            out[sp].append(pd.DataFrame({
                "date": eval_a["date"].values, "asset": asset,
                "y_pred": pred, "y_true": eval_a[target_col].values,
            }))
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in out.items()}


def run_stacking(panel, splits, features, model_kind, hpo_params, label):
    """Run M2-style stacking (h=1..5 base + Ridge meta per asset) for one model kind."""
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
                outs = per_asset_lgb_fit_predict(
                    train_panel, {"view_build": view_panel, "test": test_panel},
                    tgt, features, h_params,
                )
            else:
                outs = per_asset_cb_fit_predict(
                    train_panel, {"view_build": view_panel, "test": test_panel},
                    tgt, features, h_params,
                )
            for sp, df_p in outs.items():
                if df_p.empty: continue
                df_p = df_p[["date", "asset", "y_pred"]].rename(columns={"y_pred": f"y_pred_h{h}"})
                (base_view if sp == "view_build" else base_test)[h] = df_p

        def merge_base(d):
            ks = sorted(d.keys())
            out = d[ks[0]]
            for k in ks[1:]:
                out = out.merge(d[k], on=["date", "asset"], how="inner")
            return out
        view_base = merge_base(base_view).merge(
            panel[["date", "asset", TARGET_COL]], on=["date", "asset"], how="left",
        )
        test_base = merge_base(base_test).merge(
            panel[["date", "asset", TARGET_COL]], on=["date", "asset"], how="left",
        )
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

        print(f"      fold {fi}/{len(splits)} done ({(time.time()-t0)/60:.1f} min, total {(time.time()-t_start)/60:.1f} min)")
    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


def make_ensemble(lgb_pred: pd.DataFrame, cb_pred: pd.DataFrame) -> pd.DataFrame:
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


def run_config(cfg: dict):
    print("\n" + "#" * 80)
    print(f"# CONFIG: {cfg['name']}  (train={cfg['train']}, view={cfg['view']}, "
          f"test={cfg['test']}, step={cfg['step']})")
    print("#" * 80)
    out_dir = OUT_BASE / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data
    print("\n[1] loading data + adding derived features...")
    raw = load_final_clean_result(DATASET_PATH, date_col="Date")
    panel = build_asset_panel(
        raw, target_prefix="Return_5d_", target_name=TARGET_COL,
        include_shared=True, include_close=True, dropna_target=True,
    )
    panel = add_derived_features(panel)
    panel = add_multi_horizon_targets(panel)
    panel = panel.drop(columns=[c for c in ["close", "MarketCap_USD"] if c in panel.columns])

    all_features = get_feature_columns(panel, target_col=TARGET_COL, exclude_target_like=True)
    extras = [c for c in [f"target_{k}d" for k in [1,2,3,4]] if c in all_features]
    all_features = [c for c in all_features if c not in extras]
    features_18 = filter_features(all_features, EXCLUDE_GROUPS)
    print(f"  features (18): {len(features_18)}")

    # 2. Splits
    splits = build_nested_walk_forward_splits(
        panel, model_train_days=cfg["train"], view_build_days=cfg["view"],
        test_days=cfg["test"], step_days=cfg["step"], date_col="date",
    )
    print(f"  splits: {len(splits)} folds")
    print(splits[["fold_id", "model_train_start", "view_start", "test_start", "test_end"]].to_string(index=False))

    # 3. HPO params
    with open(HPO_LGB_PATH) as f:
        hpo_lgb = json.load(f)
    with open(HPO_CB_PATH) as f:
        tuned_all = json.load(f)
    cb_base = {k: v for k, v in tuned_all["CatBoost"].items() if not k.startswith("_")}
    hpo_cb = {str(h): cb_base for h in HORIZONS}

    # 4. LGB stacking
    lgb_parq = out_dir / "per_prediction_lgb.parquet"
    if lgb_parq.exists():
        print(f"\n[2] [SKIP] LGB parquet exists"); lgb_pred = pd.read_parquet(lgb_parq)
    else:
        print(f"\n[2] LGB stacking...")
        t0 = time.time()
        lgb_pred = run_stacking(panel, splits, features_18, "lgb", hpo_lgb, "LGB")
        print(f"  LGB stacking done in {(time.time()-t0)/60:.1f} min")
        lgb_pred.to_parquet(lgb_parq, index=False)
    quick_metrics(lgb_pred, "LGB")

    # 5. CB stacking
    cb_parq = out_dir / "per_prediction_cb.parquet"
    if cb_parq.exists():
        print(f"\n[3] [SKIP] CB parquet exists"); cb_pred = pd.read_parquet(cb_parq)
    else:
        print(f"\n[3] CB stacking...")
        t0 = time.time()
        cb_pred = run_stacking(panel, splits, features_18, "cb", hpo_cb, "CB")
        print(f"  CB stacking done in {(time.time()-t0)/60:.1f} min")
        cb_pred.to_parquet(cb_parq, index=False)
    quick_metrics(cb_pred, "CB")

    # 6. Ensemble
    ens_parq = out_dir / "per_prediction_ens.parquet"
    if ens_parq.exists():
        print(f"\n[4] [SKIP] ensemble parquet exists"); ens_pred = pd.read_parquet(ens_parq)
    else:
        print(f"\n[4] building 50/50 ensemble...")
        ens_pred = make_ensemble(lgb_pred, cb_pred)
        ens_pred.to_parquet(ens_parq, index=False)
    quick_metrics(ens_pred, "ENS")

    # 7. BL backtest (Dyn_assetIC + NoView, both bound 0.10)
    print(f"\n[5] BL backtest...")
    agg = run_bl(
        per_pred_path=ens_parq, output_dir=out_dir, run_name=cfg["name"],
        horizon_days=5, rebalance_every_n_days=5,
        model_train_days=cfg["train"], view_build_days=cfg["view"],
        test_days=cfg["test"], step_days=cfg["step"],
    )
    agg["config_name"] = cfg["name"]
    agg["train_days"]  = cfg["train"]
    return agg


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    configs = [
        {"name": "5fold_optA", "train": 2016, "view": 252, "test": 756, "step": 47},
        {"name": "5fold_optC", "train": 2520, "view": 252, "test": 252, "step": 47},
    ]
    aggs = []
    for cfg in configs:
        agg = run_config(cfg)
        aggs.append(agg)

    combined = pd.concat(aggs, ignore_index=True)
    combined.to_csv(OUT_BASE / "5fold_compare.csv", index=False)

    print("\n" + "=" * 100)
    print("=== 5-FOLD CONFIG COMPARISON (Champion + NoView) ===")
    print("=" * 100)
    cols = ["config_name", "train_days", "strategy", "mean_sharpe_ratio",
            "mean_total_return", "mean_annualized_volatility", "mean_max_drawdown",
            "win_vs_benchmark_sharpe", "win_vs_benchmark_return"]
    cols = [c for c in cols if c in combined.columns]
    print(combined[cols].round(4).to_string(index=False))

    print(f"\n[INFO] Total wall time: {(time.time()-t_total)/60:.1f} min")
    print(f"[INFO] Saved: {OUT_BASE / '5fold_compare.csv'}")


if __name__ == "__main__":
    main()
