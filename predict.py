"""
bl_pipeline/predict.py
=======================
MAIN SCRIPT 1: Walk-forward ML training + prediction for all 33 model
variants.

Reads `config.yaml` -> `predict.train_from_scratch` to choose which models
to fit from scratch. Anything in `config.models` but missing from
`train_from_scratch` is loaded from a previously bundled
`data/predictions/{name}.parquet`.

Supported model families (dispatcher):
  GBM        : LightGBM, CatBoost, LGB_CB_Ensemble
  DL Small   : Transformer_S, PatchTST_S, TFT_S                   (GPU recommended)
  DL Large   : Transformer_L, PatchTST_L, TFT_L                   (GPU recommended)
  DL XL      : Transformer_XL, PatchTST_XL, TFT_XL                (GPU recommended)
  Diverse    : LSTM_L, CNN1D_L, MLP_L                              (GPU recommended)
  Ensemble   : Ens_3way_DL, Ens_4way_DL_GBM, Ens_3way_*, Ens_6way_*
               (require the relevant base models to exist)
  Kronos     : Kronos_zeroshot_{raw,cal}, Kronos_finetuned_{raw,cal}
               (require the Kronos repo; see config.predict.kronos.repo_path)

For each freshly trained model, writes `data/predictions/{name}.parquet`
and applies Ridge per-(fold, asset) calibration on view_build (configurable).
Finally consolidates all enabled models to `outputs/all_predictions.parquet`.

Usage:
  python predict.py [--config config.yaml] [--no-csv] [--only-consolidate]
"""
from __future__ import annotations
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.data_io import load_dataset, build_asset_panel, build_expanding_walk_forward_splits
from lib.training.calibration import ridge_calibrate_per_fold_asset
from lib.training.gbm import (
    train_gbm_walk_forward, select_feature_columns,
    make_lightgbm_factory, make_catboost_factory,
)
from lib.training.ensembles import (
    weighted_average_ensemble, compute_weighting_scheme, grid_search_weights_3way,
    ridge_meta_per_asset, ridge_meta_global,
)
from lib.training.tree import train_rf_walk_forward, train_rf_walk_forward_hpo
from lib.training.linear import train_linear_walk_forward, train_linear_walk_forward_hpo
from lib.training.dl_tabular import train_mlp_walk_forward, train_mlp_walk_forward_hpo
from lib.training.hpo import load_or_run_hpo


GBM_MODELS = {"LightGBM", "CatBoost", "LGB_CB_Ensemble"}
TREE_MODELS = {"RandomForest"}
LINEAR_MODELS = {"Ridge", "Lasso"}
TABMLP_MODELS = {"MLP"}
ENSEMBLE_MODELS = {
    "Ens_3way_DL", "Ens_4way_DL_GBM",
    "Ens_3way_equal", "Ens_3way_inv_nrmse", "Ens_3way_inv_mae",
    "Ens_3way_signacc_softmax", "Ens_3way_grid_optimal",
    "Ens_3way_ridge_global_a1", "Ens_3way_ridge_per_asset_a1",
    "Ens_3way_ridge_per_asset_a10",
    "Ens_6way_equal", "Ens_6way_ridge_global_a1",
    "Ens_6way_ridge_per_asset_a1", "Ens_6way_ridge_per_asset_a5",
}
KRONOS_MODELS = {
    "Kronos_zeroshot_raw", "Kronos_zeroshot_cal",
    "Kronos_finetuned_raw", "Kronos_finetuned_cal",
}
# All others are DL models (defined per arch+size in config.predict.dl.models)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def maybe_calibrate(df: pd.DataFrame, cal_cfg: dict, horizon_days: int = 0) -> pd.DataFrame:
    if not cal_cfg.get("enabled", False): return df
    return ridge_calibrate_per_fold_asset(
        df, alpha=float(cal_cfg.get("alpha", 1.0)),
        min_view_obs=int(cal_cfg.get("min_view_obs", 30)),
        horizon_days=horizon_days,
    )


def load_predictions(preds_dir: Path, name: str) -> pd.DataFrame | None:
    p = preds_dir / f"{name}.parquet"
    if not p.exists(): return None
    return pd.read_parquet(p)


def save_predictions(df: pd.DataFrame, preds_dir: Path, name: str):
    out = preds_dir / f"{name}.parquet"
    df.to_parquet(out, index=False)
    return out


# --------------------------------------------------------------------------
# dispatchers
# --------------------------------------------------------------------------
def train_gbm_models(targets: set, panel, splits, cfg, preds_dir, cal_cfg) -> dict:
    out = {}
    target_col = cfg["predict"].get("target_col", "target_5d")
    feat_cols = select_feature_columns(panel, drop=cfg["predict"]["drop_features"], target_col=target_col)
    fillna = float(cfg["predict"]["fillna_value"])

    if "LightGBM" in targets:
        hpo_cfg = cfg["predict"].get("hpo", {})
        if hpo_cfg.get("enabled") and "lightgbm" in hpo_cfg:
            from lib.training.hpo_lgbm import hpo_lightgbm_on_fold0
            lh = hpo_cfg["lightgbm"]
            hpo_dir = Path(__file__).resolve().parent / cfg["predict"].get("hpo_dir", "outputs/hpo_params")
            key = f"lightgbm_{cfg['predict'].get('target_col','target_5d')}"
            params = load_or_run_hpo(hpo_dir, key,
                lambda: hpo_lightgbm_on_fold0(panel, splits, feat_cols,
                    target_col=target_col, n_trials=lh.get("n_trials", 30),
                    cv_splits=lh.get("cv_splits", 5), seed=42, fillna_value=fillna),
                force=lh.get("force", False))
            print(f"\n[predict] === Training LightGBM (HPO-tuned, per-horizon Optuna) === params={params}")
        else:
            params = cfg["predict"]["lightgbm_params"]
            print(f"\n[predict] === Training LightGBM ===")
        df = train_gbm_walk_forward(panel, splits, feat_cols, make_lightgbm_factory(params),
                                      "LightGBM", fillna_value=fillna, target_col=target_col)
        df = maybe_calibrate(df, cal_cfg, horizon_days=int(cfg["bl"].get("horizon_days", 0)))
        save_predictions(df, preds_dir, "LightGBM"); out["LightGBM"] = df
    if "CatBoost" in targets:
        params = cfg["predict"]["catboost_params"]
        print(f"\n[predict] === Training CatBoost ===")
        df = train_gbm_walk_forward(panel, splits, feat_cols, make_catboost_factory(params),
                                      "CatBoost", fillna_value=fillna, target_col=target_col)
        df = maybe_calibrate(df, cal_cfg, horizon_days=int(cfg["bl"].get("horizon_days", 0)))
        save_predictions(df, preds_dir, "CatBoost"); out["CatBoost"] = df
    if "LGB_CB_Ensemble" in targets:
        print(f"\n[predict] === Building LGB_CB_Ensemble ===")
        # ensure base models are loaded
        for m in ("LightGBM", "CatBoost"):
            if m not in out:
                d = load_predictions(preds_dir, m)
                if d is None: raise SystemExit(f"need {m}.parquet for LGB_CB_Ensemble; train it first")
                out[m] = d
        weights = cfg["predict"]["ensemble_weights"]
        df = weighted_average_ensemble({"LightGBM": out["LightGBM"], "CatBoost": out["CatBoost"]},
                                         weights=weights, model_name="LGB_CB_Ensemble")
        save_predictions(df, preds_dir, "LGB_CB_Ensemble"); out["LGB_CB_Ensemble"] = df
    return out


def train_tree_models(targets: set, panel, splits, cfg, preds_dir, cal_cfg) -> dict:
    if not targets: return {}
    target_col = cfg["predict"].get("target_col", "target_5d")
    feat_cols = select_feature_columns(panel, drop=cfg["predict"]["drop_features"], target_col=target_col)
    fillna = float(cfg["predict"]["fillna_value"])
    h = int(cfg["bl"].get("horizon_days", 0))
    hpo_cfg = cfg["predict"].get("hpo", {})
    out = {}
    if "RandomForest" in targets:
        if hpo_cfg.get("enabled") and "rf" in hpo_cfg:
            rf_hpo = hpo_cfg["rf"]
            print(f"\n[predict] === Training RandomForest (HPO per fold, RandomizedSearchCV) ===")
            df = train_rf_walk_forward_hpo(
                panel, splits, feat_cols,
                param_distributions=rf_hpo["param_distributions"],
                n_iter=rf_hpo.get("n_iter", 20), cv_splits=rf_hpo.get("cv_splits", 3),
                model_name="RandomForest", fillna_value=fillna, target_col=target_col,
            )
        else:
            params = cfg["predict"].get("rf_params", {"n_estimators": 500, "max_features": "sqrt",
                                                      "min_samples_leaf": 20, "n_jobs": -1, "random_state": 42})
            print(f"\n[predict] === Training RandomForest === (params={params})")
            df = train_rf_walk_forward(panel, splits, feat_cols, params, "RandomForest",
                                         fillna_value=fillna, target_col=target_col)
        df = maybe_calibrate(df, cal_cfg, horizon_days=h)
        save_predictions(df, preds_dir, "RandomForest"); out["RandomForest"] = df
    return out


def train_linear_models(targets: set, panel, splits, cfg, preds_dir, cal_cfg) -> dict:
    if not targets: return {}
    target_col = cfg["predict"].get("target_col", "target_5d")
    feat_cols = select_feature_columns(panel, drop=cfg["predict"]["drop_features"], target_col=target_col)
    fillna = float(cfg["predict"]["fillna_value"])
    h = int(cfg["bl"].get("horizon_days", 0))
    hpo_cfg = cfg["predict"].get("hpo", {})
    out = {}
    if "Ridge" in targets:
        if hpo_cfg.get("enabled") and "ridge" in hpo_cfg:
            rh = hpo_cfg["ridge"]
            print(f"\n[predict] === Training Ridge (HPO per fold, GridSearchCV alphas={rh['alpha_grid']}) ===")
            df = train_linear_walk_forward_hpo(
                panel, splits, feat_cols, "ridge",
                alpha_grid=rh["alpha_grid"], base_params={"fit_intercept": True, "random_state": 42},
                cv_splits=rh.get("cv_splits", 5),
                model_name="Ridge", fillna_value=fillna, target_col=target_col,
            )
        else:
            params = cfg["predict"].get("ridge_params", {"alpha": 1.0, "fit_intercept": True, "random_state": 42})
            print(f"\n[predict] === Training Ridge === (params={params})")
            df = train_linear_walk_forward(panel, splits, feat_cols, "ridge", params, "Ridge",
                                             fillna_value=fillna, target_col=target_col)
        df = maybe_calibrate(df, cal_cfg, horizon_days=h)
        save_predictions(df, preds_dir, "Ridge"); out["Ridge"] = df
    if "Lasso" in targets:
        if hpo_cfg.get("enabled") and "lasso" in hpo_cfg:
            lh = hpo_cfg["lasso"]
            print(f"\n[predict] === Training Lasso (HPO per fold, GridSearchCV alphas={lh['alpha_grid']}) ===")
            df = train_linear_walk_forward_hpo(
                panel, splits, feat_cols, "lasso",
                alpha_grid=lh["alpha_grid"],
                base_params={"fit_intercept": True, "max_iter": 50000, "random_state": 42},
                cv_splits=lh.get("cv_splits", 5),
                model_name="Lasso", fillna_value=fillna, target_col=target_col,
            )
        else:
            params = cfg["predict"].get("lasso_params", {"alpha": 0.001, "fit_intercept": True,
                                                           "max_iter": 20000, "random_state": 42})
            print(f"\n[predict] === Training Lasso === (params={params})")
            df = train_linear_walk_forward(panel, splits, feat_cols, "lasso", params, "Lasso",
                                             fillna_value=fillna, target_col=target_col)
        df = maybe_calibrate(df, cal_cfg, horizon_days=h)
        save_predictions(df, preds_dir, "Lasso"); out["Lasso"] = df
    return out


def train_tabmlp_models(targets: set, panel, splits, cfg, preds_dir, cal_cfg) -> dict:
    if not targets: return {}
    target_col = cfg["predict"].get("target_col", "target_5d")
    feat_cols = select_feature_columns(panel, drop=cfg["predict"]["drop_features"], target_col=target_col)
    fillna = float(cfg["predict"]["fillna_value"])
    h = int(cfg["bl"].get("horizon_days", 0))
    hpo_cfg = cfg["predict"].get("hpo", {})
    out = {}
    if "MLP" in targets:
        if hpo_cfg.get("enabled") and "mlp" in hpo_cfg:
            mh = hpo_cfg["mlp"]
            print(f"\n[predict] === Training MLP (HPO per fold, GridSearchCV) ===")
            df = train_mlp_walk_forward_hpo(
                panel, splits, feat_cols,
                param_grid=mh["param_grid"], cv_splits=mh.get("cv_splits", 3),
                base_params=mh.get("base_params", {"solver": "adam", "batch_size": 256,
                                                     "max_iter": 200, "activation": "relu"}),
                model_name="MLP", fillna_value=fillna, target_col=target_col,
            )
        else:
            params = cfg["predict"].get("mlp_params", {
                "hidden_layer_sizes": (128, 64, 32), "activation": "relu", "solver": "adam",
                "alpha": 1e-4, "batch_size": 256, "learning_rate_init": 1e-3,
                "max_iter": 200, "early_stopping": True, "validation_fraction": 0.1,
                "n_iter_no_change": 8, "random_state": 42,
            })
            print(f"\n[predict] === Training MLP (basic feedforward) === (params={params})")
            df = train_mlp_walk_forward(panel, splits, feat_cols, params, "MLP",
                                          fillna_value=fillna, target_col=target_col)
        df = maybe_calibrate(df, cal_cfg, horizon_days=h)
        save_predictions(df, preds_dir, "MLP"); out["MLP"] = df
    return out


def reuse_existing_dl(targets: set, panel, splits, cfg, preds_dir, cal_cfg, project_root: Path) -> dict:
    """For LSTM / Transformer in the basic7 set:
       - If HPO enabled: per-horizon Optuna on fold 0, then full retrain on all folds with best params.
       - Else: reuse existing _L parquets (calibrated).
    """
    if not targets: return {}
    hpo_cfg = cfg["predict"].get("hpo", {})
    h = int(cfg["bl"].get("horizon_days", 0))
    out = {}

    if hpo_cfg.get("enabled") and "dl_seq" in hpo_cfg:
        from lib.training.hpo_dl import hpo_dl_on_fold0
        from lib.training.dl_pooled import train_dl_pooled
        target_col = cfg["predict"].get("target_col", "target_5d")
        feat_cols_dl = select_feature_columns(panel, drop=cfg["predict"]["drop_features"], target_col=target_col)
        # Fill NaN for DL
        panel_dl = panel.copy(); panel_dl[feat_cols_dl] = panel_dl[feat_cols_dl].fillna(float(cfg["predict"]["fillna_value"]))
        dh = hpo_cfg["dl_seq"]
        lookback = dh.get("lookback", 30); batch_size = dh.get("batch_size", 256)
        max_epochs = dh.get("max_epochs", 60); patience = dh.get("patience", 8)
        n_trials = dh.get("n_trials", 20)
        hpo_dir = Path(__file__).resolve().parent / cfg["predict"].get("hpo_dir", "outputs/hpo_params")
        mapping = {"LSTM": "lstm", "Transformer": "transformer"}
        for new_name, arch in mapping.items():
            if new_name not in targets: continue
            key = f"{arch}_{target_col}"
            best = load_or_run_hpo(hpo_dir, key,
                lambda: hpo_dl_on_fold0(panel_dl, splits, feat_cols_dl, arch,
                    n_trials=n_trials, lookback=lookback, batch_size=batch_size,
                    max_epochs=max_epochs, patience=patience, seed=42, target_col=target_col),
                force=dh.get("force", False))
            print(f"\n[predict] === Training {new_name} (HPO-tuned) === best={best}")
            # Build arch_kwargs from best
            arch_kwargs = {"d_model": best["d_model"], "n_layers": best["n_layers"], "dropout": best["dropout"]}
            if arch == "transformer":
                arch_kwargs["n_heads"] = best["n_heads"]
            train_cfg = {"lookback": lookback, "batch_size": batch_size,
                          "max_epochs": dh.get("retrain_max_epochs", max_epochs+20),
                          "patience": dh.get("retrain_patience", patience+4),
                          "lr": best["lr"], "weight_decay": 1e-5, "seed": 42}
            df = train_dl_pooled(panel_dl, splits, feat_cols_dl, arch, arch_kwargs, train_cfg,
                                   new_name, target_col=target_col)
            df = maybe_calibrate(df, cal_cfg, horizon_days=h)
            save_predictions(df, preds_dir, new_name); out[new_name] = df
        return out

    # Fallback: reuse existing _L parquets
    src_dir = cfg["predict"].get("dl_source_dir")
    if not src_dir:
        return {}
    src_dir = project_root / src_dir
    mapping = {"LSTM": "LSTM_L", "Transformer": "Transformer_L"}
    for new_name, src_name in mapping.items():
        if new_name not in targets: continue
        src = src_dir / f"{src_name}.parquet"
        if not src.exists():
            print(f"[predict] [WARN] {src} not found; cannot reuse {new_name}")
            continue
        df = pd.read_parquet(src).copy()
        df["model"] = new_name
        df = maybe_calibrate(df, cal_cfg, horizon_days=h)
        save_predictions(df, preds_dir, new_name); out[new_name] = df
        print(f"\n[predict] === Reused {new_name}  (from {src.relative_to(project_root)}, calibrated) ===")
    return out


def train_dl_models(targets: set, panel, splits, cfg, preds_dir, cal_cfg) -> dict:
    """Train each DL variant in `targets` using lib/training/dl_pooled.train_dl_pooled."""
    if not targets: return {}
    from lib.training.dl_pooled import train_dl_pooled

    dl_cfg = cfg["predict"]["dl"]
    feat_cols = select_feature_columns(panel, drop=cfg["predict"]["drop_features"],
                                          target_col=cfg["predict"].get("target_col", "target_5d"))
    # Fill NaN
    panel = panel.copy()
    panel[feat_cols] = panel[feat_cols].fillna(float(cfg["predict"]["fillna_value"]))

    out = {}
    for model_name in sorted(targets):
        if model_name not in dl_cfg["models"]:
            print(f"  [SKIP] {model_name}: not configured under predict.dl.models")
            continue
        arch = dl_cfg["models"][model_name]["arch"]
        size = dl_cfg["models"][model_name]["size"]
        size_cfg = dl_cfg[size]
        # Build arch_kwargs based on architecture type
        arch_kwargs = {"d_model": size_cfg["d_model"], "dropout": size_cfg["dropout"]}
        if arch in ("transformer", "patchtst", "tft"):
            arch_kwargs["n_heads"] = size_cfg["n_heads"]
        if arch in ("transformer", "patchtst"):
            arch_kwargs["n_layers"] = size_cfg["n_layers"]
        if arch == "patchtst":
            arch_kwargs["patch_len"] = dl_cfg.get("patchtst_patch_len", 5)
            arch_kwargs["stride"]    = dl_cfg.get("patchtst_stride", 5)
        if arch == "lstm":
            arch_kwargs["n_layers"] = size_cfg["n_layers"]
        train_cfg = {
            "lookback": dl_cfg["lookback"],
            "batch_size": dl_cfg["batch_size"],
            "max_epochs": size_cfg["max_epochs"],
            "patience": size_cfg["patience"],
            "lr": size_cfg["lr"],
            "weight_decay": dl_cfg["weight_decay"],
            "seed": dl_cfg["seed"],
        }
        print(f"\n[predict] === Training {model_name}  arch={arch} size={size} ===")
        print(f"  arch_kwargs={arch_kwargs}  train_cfg={train_cfg}")
        df = train_dl_pooled(panel, splits, feat_cols, arch, arch_kwargs, train_cfg, model_name,
                              target_col=cfg["predict"].get("target_col", "target_5d"))
        # Apply Ridge calibration if enabled (for uniform pipeline w/ GBM/linear/tree/MLP)
        df = maybe_calibrate(df, cal_cfg, horizon_days=int(cfg["bl"].get("horizon_days", 0)))
        save_predictions(df, preds_dir, model_name); out[model_name] = df
    return out


def train_ensemble_models(targets: set, panel, splits, cfg, preds_dir, cal_cfg) -> dict:
    """Build ensembles. Requires base model parquets to exist."""
    if not targets: return {}
    ens_cfg = cfg["predict"]["ensembles"]
    threeway = ens_cfg["threeway_dl_members"]
    fourway_extra = ens_cfg["fourway_extra"]
    sixway_extras = ens_cfg["sixway_diverse_extras"]
    out = {}

    # Load base model predictions on demand
    def _load(names: list) -> dict:
        result = {}
        for n in names:
            d = load_predictions(preds_dir, n)
            if d is None:
                raise SystemExit(f"[ensemble] base model {n}.parquet missing; train or restore it first")
            result[n] = d
        return result

    # Ens_3way_DL = simple equal average of 3 DL members (also = Ens_3way_equal)
    if "Ens_3way_DL" in targets:
        bases = _load(threeway)
        df = weighted_average_ensemble(bases, {n: 1/3 for n in threeway}, "Ens_3way_DL")
        save_predictions(df, preds_dir, "Ens_3way_DL"); out["Ens_3way_DL"] = df

    if "Ens_4way_DL_GBM" in targets:
        bases = _load(threeway + [fourway_extra])
        df = weighted_average_ensemble(bases, {n: 1/4 for n in (threeway + [fourway_extra])},
                                          "Ens_4way_DL_GBM")
        save_predictions(df, preds_dir, "Ens_4way_DL_GBM"); out["Ens_4way_DL_GBM"] = df

    # 3-way weighting variants
    for scheme in ("equal", "inv_nrmse", "inv_mae", "signacc_softmax", "grid_optimal"):
        name = f"Ens_3way_{scheme}"
        if name not in targets: continue
        bases = _load(threeway)
        if scheme == "grid_optimal":
            w, _ = grid_search_weights_3way(bases, threeway, n_grid=ens_cfg.get("grid_search_n_grid", 10))
        else:
            w = compute_weighting_scheme(scheme, bases, threeway,
                                          temp=ens_cfg.get("signacc_softmax_temp", 50.0))
        df = weighted_average_ensemble(bases, w, name)
        save_predictions(df, preds_dir, name); out[name] = df

    # 3-way Ridge meta
    for name, alpha, kind in [
        ("Ens_3way_ridge_global_a1",     1.0,  "global"),
        ("Ens_3way_ridge_per_asset_a1",  1.0,  "per_asset"),
        ("Ens_3way_ridge_per_asset_a10", 10.0, "per_asset"),
    ]:
        if name not in targets: continue
        bases = _load(threeway)
        if kind == "global":
            df = ridge_meta_global(bases, alpha, name,
                                     min_view_obs=ens_cfg.get("ridge_global_min_view_obs", 100))
        else:
            df = ridge_meta_per_asset(bases, alpha, name,
                                        min_view_obs=ens_cfg.get("ridge_per_asset_min_view_obs", 30))
        save_predictions(df, preds_dir, name); out[name] = df

    # 6-way diverse
    sixway = threeway + sixway_extras
    if "Ens_6way_equal" in targets:
        bases = _load(sixway)
        df = weighted_average_ensemble(bases, {n: 1/6 for n in sixway}, "Ens_6way_equal")
        save_predictions(df, preds_dir, "Ens_6way_equal"); out["Ens_6way_equal"] = df
    for name, alpha, kind in [
        ("Ens_6way_ridge_global_a1",    1.0, "global"),
        ("Ens_6way_ridge_per_asset_a1", 1.0, "per_asset"),
        ("Ens_6way_ridge_per_asset_a5", 5.0, "per_asset"),
    ]:
        if name not in targets: continue
        bases = _load(sixway)
        if kind == "global":
            df = ridge_meta_global(bases, alpha, name,
                                     min_view_obs=ens_cfg.get("ridge_global_min_view_obs", 100))
        else:
            df = ridge_meta_per_asset(bases, alpha, name,
                                        min_view_obs=ens_cfg.get("ridge_per_asset_min_view_obs", 30))
        save_predictions(df, preds_dir, name); out[name] = df

    return out


def train_kronos_models(targets: set, panel, splits, cfg, preds_dir, project_root) -> dict:
    if not targets: return {}
    from lib.training.kronos import train_kronos_family
    k_cfg = cfg["predict"]["kronos"]
    out_dir = project_root / cfg["paths"]["kronos_finetune_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ohlc_path = project_root / cfg["paths"]["ohlc_parquet"]
    if not ohlc_path.exists():
        raise SystemExit(f"[kronos] OHLC parquet not found: {ohlc_path}  (needed for Kronos)")
    repo_path = k_cfg.get("repo_path", None)
    print(f"\n[predict] === Kronos family ({sorted(targets)}) ===")
    print(f"  kronos repo: {repo_path or '(must be importable; set predict.kronos.repo_path)'}")
    out = train_kronos_family(
        panel=panel, splits=splits, ohlc_path=ohlc_path,
        kronos_cfg=k_cfg, targets=targets, output_dir=out_dir,
        kronos_repo_path=repo_path,
        target_col=cfg["predict"].get("target_col", "target_5d"),
    )
    for name, df in out.items():
        save_predictions(df, preds_dir, name)
    return out


# --------------------------------------------------------------------------
# consolidator
# --------------------------------------------------------------------------
def consolidate_to_all_predictions(cfg: dict, project_root: Path, write_csv: bool):
    preds_dir = project_root / cfg["paths"]["predictions_dir"]
    out_parq  = project_root / cfg["paths"]["all_predictions_out"]
    out_parq.parent.mkdir(parents=True, exist_ok=True)

    keep_cols = ["model", "fold_id", "evaluation_split", "date", "asset",
                 "y_pred", "y_true", "valid_pair",
                 "error", "abs_error", "sq_error",
                 "true_sign", "pred_sign", "correct_sign"]

    parts, included, skipped, missing, bad = [], 0, 0, 0, 0
    print(f"\n{'Model':<32} {'Status':<10} {'Rows':>8}")
    print("-" * 55)
    for entry in cfg["models"]:
        name = entry["name"]
        if not entry.get("include", True):
            print(f"{name:<32} {'SKIP':<10} {'--':>8}"); skipped += 1; continue
        df = load_predictions(preds_dir, name)
        if df is None:
            print(f"{name:<32} {'MISSING':<10} {'--':>8}"); missing += 1; continue
        df["model"] = name
        miss_cols = [c for c in keep_cols if c not in df.columns]
        if miss_cols:
            print(f"{name:<32} {'BAD':<10}  missing={miss_cols}"); bad += 1; continue
        parts.append(df[keep_cols].copy())
        print(f"{name:<32} {'OK':<10} {len(df):>8,}"); included += 1
    if not parts:
        raise SystemExit("[predict] no parquets loaded; check data/predictions/")

    combined = pd.concat(parts, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(["model", "fold_id", "evaluation_split",
                                      "date", "asset"]).reset_index(drop=True)
    print("-" * 55)
    print(f"Included: {included} | Skipped: {skipped} | Missing: {missing} | Bad: {bad}")
    print(f"Total: {len(combined):,} rows  ({combined['model'].nunique()} models)")

    combined.to_parquet(out_parq, index=False)
    print(f"\n[predict] wrote {out_parq}  ({out_parq.stat().st_size/1e6:.1f} MB)")
    if write_csv:
        out_csv = out_parq.with_suffix(".csv")
        combined.to_csv(out_csv, index=False)
        print(f"[predict] wrote {out_csv}  ({out_csv.stat().st_size/1e6:.1f} MB)")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Walk-forward ML training + consolidation.")
    parser.add_argument("--config", type=str, default=str(project_root / "config.yaml"))
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--only-consolidate", action="store_true")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.only_consolidate:
        print("[predict] --only-consolidate: skipping ML training")
        consolidate_to_all_predictions(cfg, project_root, write_csv=not args.no_csv)
        print(f"\n[predict] done in {time.time()-t0:.1f}s")
        return

    # 1. data
    print("[predict] loading dataset + building asset panel...")
    df = load_dataset(project_root / cfg["paths"]["dataset_csv"], date_col="Date")
    target_col = cfg["predict"].get("target_col", "target_5d")
    target_prefix = cfg["predict"].get("target_prefix", "Return_5d_")
    panel = build_asset_panel(df, date_col="Date", target_prefix=target_prefix,
                               target_name=target_col, include_shared=True,
                               include_close=True, dropna_target=True)
    wf = cfg["walk_forward"]
    splits = build_expanding_walk_forward_splits(
        panel, wf["initial_train_days"], wf["view_build_days"],
        wf["test_days"], wf["step_days"], date_col="date"
    )
    print(f"  panel: {len(panel):,} rows  splits: {len(splits)} folds")

    preds_dir = project_root / cfg["paths"]["predictions_dir"]
    preds_dir.mkdir(parents=True, exist_ok=True)
    cal_cfg = cfg["predict"].get("ridge_calibration", {"enabled": False})

    # 2. partition train_from_scratch by family
    targets = set(cfg["predict"]["train_from_scratch"])
    print(f"\n[predict] train_from_scratch = {sorted(targets)}  ({len(targets)} models)")

    gbm_targets    = targets & GBM_MODELS
    tree_targets   = targets & TREE_MODELS
    linear_targets = targets & LINEAR_MODELS
    tabmlp_targets = targets & TABMLP_MODELS
    kronos_targets = targets & KRONOS_MODELS
    ens_targets    = targets & ENSEMBLE_MODELS
    reuse_dl       = targets & {"LSTM", "Transformer"}     # reuse existing _L parquets
    # DL = everything else not handled above (Transformer_S/L/XL, PatchTST_*, TFT_*, LSTM_L, etc.)
    dl_targets     = (targets - GBM_MODELS - TREE_MODELS - LINEAR_MODELS - TABMLP_MODELS
                      - KRONOS_MODELS - ENSEMBLE_MODELS - reuse_dl)

    fresh_preds = {}

    # 3. train each family in order: tabular families -> DL -> reuse-DL -> ensembles -> Kronos
    if gbm_targets:
        fresh_preds.update(train_gbm_models(gbm_targets, panel, splits, cfg, preds_dir, cal_cfg))
    if tree_targets:
        fresh_preds.update(train_tree_models(tree_targets, panel, splits, cfg, preds_dir, cal_cfg))
    if linear_targets:
        fresh_preds.update(train_linear_models(linear_targets, panel, splits, cfg, preds_dir, cal_cfg))
    if tabmlp_targets:
        fresh_preds.update(train_tabmlp_models(tabmlp_targets, panel, splits, cfg, preds_dir, cal_cfg))
    if dl_targets:
        fresh_preds.update(train_dl_models(dl_targets, panel, splits, cfg, preds_dir, cal_cfg))
    if reuse_dl:
        fresh_preds.update(reuse_existing_dl(reuse_dl, panel, splits, cfg, preds_dir, cal_cfg, project_root))
    if ens_targets:
        fresh_preds.update(train_ensemble_models(ens_targets, panel, splits, cfg, preds_dir, cal_cfg))
    if kronos_targets:
        fresh_preds.update(train_kronos_models(kronos_targets, panel, splits, cfg, preds_dir, project_root))

    # 4. consolidate
    print(f"\n[predict] === Consolidating enabled models ===")
    consolidate_to_all_predictions(cfg, project_root, write_csv=not args.no_csv)

    # 5. TEST-split summary
    if fresh_preds:
        rows = []
        for name, df in fresh_preds.items():
            t = df[(df["evaluation_split"] == "test") & df["valid_pair"]]
            if len(t) == 0: continue
            rows.append({
                "model": name,
                "rmse": float(t["sq_error"].mean() ** 0.5),
                "mae":  float(t["abs_error"].mean()),
                "sign_acc": float(t["correct_sign"].mean()),
                "n": int(len(t)),
            })
        if rows:
            print(f"\n[predict] freshly trained models, TEST-split summary:")
            print(pd.DataFrame(rows).round(4).to_string(index=False))

    print(f"\n[predict] total wall time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
