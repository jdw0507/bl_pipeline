"""DJ30_main.py — orchestrator for DJ30 (or any UniverseSpec) BL pipeline.

End-to-end:
  1. Fetch OHLC + share counts (yfinance, cached)
  2. Fetch macro variables (VIX, MOVE, FRED) — reuse legacy CSV if present
  3. Build wide dataset CSV with time-varying universe mask
  4. Write a horizon-specific config YAML
  5. Run predict.py (per-fold HPO training, 7-model menu)
  6. Run bl_modeling_tv.py (BL grid with time-varying universe — TV variant)
  7. Run μ_BL evaluation and generate reports

Reusable: pass any UniverseSpec subclass (DJ30Universe, future SP500Universe).

Usage:
  python DJ30_main.py --steps data,predict,bl,report
  python DJ30_main.py --steps data          # build dataset only
  python DJ30_main.py --steps predict,bl    # skip data (already built), train + BL
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import yaml

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))

from lib.universe import DJ30Universe, SP500Universe
from lib.data_fetch.dataset_builder import build_dataset


# ----------------------------------------------------------------------
# defaults
# ----------------------------------------------------------------------
UNIVERSE_REGISTRY = {
    "DJ30":  DJ30Universe,
    "SP500": SP500Universe,
}


def make_config(
    universe_name: str,
    horizon_days: int,
    horizon_label: str,
    dataset_csv: Path,
    train_frac: float | None = 0.70,
    initial_train_days: int | None = None,
    out_yaml: Path | None = None,
) -> dict:
    """Synthesize a config dict suitable for predict.py + bl_modeling_tv.py.

    Walk-forward parameters:
      - if `initial_train_days` provided, use it verbatim (preferred for
        cross-universe comparability, e.g. 1260d to match 22-asset 63dlong)
      - else derive from `train_frac` (legacy 70/30 mode)
    """
    universe = UNIVERSE_REGISTRY[universe_name]()
    union = universe.union()

    import pandas as pd
    df = pd.read_csv(dataset_csv, usecols=["Date"], parse_dates=["Date"])
    T = len(df)
    if initial_train_days is None:
        if train_frac is None: train_frac = 0.70
        initial_train_days = int(round(train_frac * T))
    view_build_days    = 252
    test_days          = horizon_days
    step_days          = horizon_days

    cfg = {
        "paths": {
            "dataset_csv":         str(dataset_csv.relative_to(THIS)),
            "predictions_dir":     f"data/predictions_{universe_name.lower()}_{horizon_label}",
            "all_predictions_out": f"outputs/all_predictions_{universe_name.lower()}_{horizon_label}.parquet",
            "bl_outputs_dir":      f"outputs/bl_nrmse_{universe_name.lower()}_{horizon_label}",
            "tnx_cache":           f"outputs/bl_nrmse_{universe_name.lower()}_{horizon_label}/yields_TNX.parquet",
        },
        # Universe = union of ever-member tickers (44 for DJ30 over 2013-2026)
        # Time-varying mask is encoded in the CSV (NaN for non-member dates).
        "assets": union,
        "universe": {
            "name": universe_name,
            "time_varying": True,
            "min_active_assets": 10,    # require at least 10 active for BL
        },
        "predict": {
            "train_from_scratch":
                ["RandomForest", "LightGBM", "Ridge", "Lasso", "MLP", "LSTM", "Transformer"],
            "drop_features": ["close", "MarketCap_USD", "MarketCap_Weight"],
            "fillna_value": 0.0,
            "target_col": f"target_{horizon_label}",
            "target_prefix": f"Return_{horizon_label}_",
            "ridge_calibration": {"enabled": True, "alpha": 1.0, "min_view_obs": 30},
            # HPO settings — identical to legacy config_63dlong_hpo
            "hpo": {
                "enabled": True,
                "ridge": {"alpha_grid": [1e-4, 1e-3, 1e-2, 0.1, 1.0, 3.0, 10.0, 30.0,
                                          100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0],
                          "cv_splits": 5},
                "lasso": {"alpha_grid": [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5,
                                          1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
                          "cv_splits": 5},
                "rf":    {"n_iter": 20, "cv_splits": 3,
                          "param_distributions": {
                              "n_estimators": [300, 500, 800],
                              "max_depth":    [None, 8, 16, 32],
                              "min_samples_leaf": [5, 10, 20, 50],
                              "max_features": ["sqrt", 0.3, 0.5, 1.0],
                          }},
                "lightgbm": {"n_trials": 30, "cv_splits": 5},
                "mlp": {"cv_splits": 3,
                        "param_grid": {
                            "hidden_layer_sizes": [[64], [128, 64], [128, 64, 32], [256, 128, 64]],
                            "alpha":              [1e-5, 1e-4, 1e-3],
                            "learning_rate_init": [1e-4, 1e-3],
                        },
                        "base_params": {"solver": "adam", "batch_size": 256,
                                         "max_iter": 200, "activation": "relu"}},
                "dl_seq": {"n_trials": 20, "lookback": 30, "batch_size": 256,
                           "max_epochs": 60, "patience": 8,
                           "retrain_max_epochs": 80, "retrain_patience": 12},
            },
            "hpo_dir": f"outputs/hpo_params_{universe_name.lower()}_{horizon_label}",
        },
        # Walk-forward 70/30 expanding window
        "walk_forward": {
            "initial_train_days": initial_train_days,
            "view_build_days":    view_build_days,
            "test_days":          test_days,
            "step_days":          step_days,
        },
        "bl": {
            "horizon_days":  horizon_days,
            "rebal_days":    horizon_days,
            "T_win":         252,
            "epsilon_nrmse": 0.05,
            "lambda_floor":  1.0,
            "rf_source":     "^TNX",
            "rf_periodicity": 252,
            "taus": [
                {"name": "1_over_T", "value": 1.0 / 252.0},
                {"name": "0.025",    "value": 0.025},
                {"name": "0.05",     "value": 0.05},
            ],
            "omega_types": ["Main", "Robust"],
            "include_noview_baseline": True,
            "mvo": {
                "long_only": True, "sum_to_one": True,
                "weight_lower_bound": 0.0, "weight_upper_bound": 1.0,
                "solver_primary": "OSQP",
                "solver_fallback": ["ECOS", "SCS"],
            },
        },
        # model registry (predict.py wants this list)
        "models": [
            {"name": "RandomForest", "include": True, "group": "Tree"},
            {"name": "LightGBM",     "include": True, "group": "Tree"},
            {"name": "Ridge",        "include": True, "group": "Linear"},
            {"name": "Lasso",        "include": True, "group": "Linear"},
            {"name": "MLP",          "include": True, "group": "NN_tabular"},
            {"name": "LSTM",         "include": True, "group": "NN_seq"},
            {"name": "Transformer",  "include": True, "group": "NN_seq"},
        ],
    }
    if out_yaml is not None:
        out_yaml.parent.mkdir(parents=True, exist_ok=True)
        with open(out_yaml, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, sort_keys=False, allow_unicode=True)
        print(f"[config] wrote {out_yaml}")
    return cfg


# ----------------------------------------------------------------------
# step runners
# ----------------------------------------------------------------------
def step_data(universe_name: str, start: str, end: str, horizon_days: int):
    universe = UNIVERSE_REGISTRY[universe_name]()
    horizon_label = f"{horizon_days}d"
    out_csv = THIS / "data" / f"bl_v4_dataset_{universe_name.lower()}_{horizon_label}.csv"
    ohlc_cache = THIS / "data" / f"ohlc_{universe_name.lower()}"
    macro_cache = THIS / "data" / f"macro_{universe_name.lower()}.parquet"
    # try to reuse macro from existing legacy dataset
    legacy = THIS / "data" / "bl_v3_dataset_63d.csv"
    print(f"\n=== STEP: build dataset ({universe_name}, horizon={horizon_days}d) ===")
    t0 = time.time()
    build_dataset(
        universe=universe,
        start=start, end=end,
        out_csv=out_csv,
        ohlc_cache_dir=ohlc_cache,
        macro_cache=macro_cache,
        legacy_macro_csv=legacy if legacy.exists() else None,
        horizons=(5, 21, 63),
    )
    print(f"[data] total wall time: {(time.time()-t0)/60:.1f} min\n")
    return out_csv


def step_config(universe_name: str, horizon_days: int, train_frac: float,
                initial_train_days: int | None = None):
    horizon_label = f"{horizon_days}d"
    out_csv = THIS / "data" / f"bl_v4_dataset_{universe_name.lower()}_{horizon_label}.csv"
    if not out_csv.exists():
        raise SystemExit(f"Dataset {out_csv} missing — run --steps data first.")
    suffix = "_match22" if initial_train_days == 1260 else ""
    cfg_path = THIS / f"config_{horizon_label}_hpo_{universe_name.lower()}{suffix}.yaml"
    make_config(universe_name, horizon_days, horizon_label, out_csv,
                train_frac=train_frac, initial_train_days=initial_train_days,
                out_yaml=cfg_path)
    return cfg_path


def step_predict(cfg_path: Path):
    print(f"\n=== STEP: predict ({cfg_path.name}) ===")
    import subprocess
    cmd = ["python", "predict.py", "--config", str(cfg_path.name)]
    print("  $", " ".join(cmd))
    subprocess.check_call(cmd, cwd=THIS)


def step_bl(cfg_path: Path, use_tv: bool = True):
    print(f"\n=== STEP: bl ({cfg_path.name}, TV={use_tv}) ===")
    import subprocess
    script = "bl_modeling_tv.py" if use_tv else "bl_modeling.py"
    cmd = ["python", script, "--config", str(cfg_path.name)]
    print("  $", " ".join(cmd))
    subprocess.check_call(cmd, cwd=THIS)


def step_eval(cfg_path: Path):
    print(f"\n=== STEP: μ_BL eval ({cfg_path.name}) ===")
    import subprocess
    cmd = ["python", "compute_mu_bl_eval.py",
           "--config", str(cfg_path.name),
           "--omega", "Robust", "--tau", "1_over_T", "--also_noview"]
    print("  $", " ".join(cmd))
    subprocess.check_call(cmd, cwd=THIS)


def step_report(universe_name: str, horizon_days: int):
    horizon_label = f"{horizon_days}d"
    horizon_key = f"{horizon_label}_hpo_{universe_name.lower()}"
    print(f"\n=== STEP: reports ({horizon_key}) ===")
    import subprocess
    for script in ["make_report.py", "make_equity_curves.py", "make_interactive.py"]:
        cmd = ["python", script, "--horizon", horizon_key]
        print("  $", " ".join(cmd))
        try:
            subprocess.check_call(cmd, cwd=THIS)
        except subprocess.CalledProcessError as e:
            print(f"  ! {script} failed ({e.returncode}); add '{horizon_key}' "
                  f"to HORIZON_SPECS/HORIZON_CFG dict first.")


# ----------------------------------------------------------------------
# entry
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="DJ30", choices=list(UNIVERSE_REGISTRY))
    ap.add_argument("--start", default="2013-02-14",
                    help="Earliest trading date for dataset")
    ap.add_argument("--end",   default="2026-04-02",
                    help="Latest trading date for dataset")
    ap.add_argument("--horizon", type=int, default=63,
                    help="Forecast horizon in trading days (default 63 = 63dlong)")
    ap.add_argument("--train_frac", type=float, default=0.70)
    ap.add_argument("--initial_train_days", type=int, default=None,
                    help="If given, overrides train_frac. Use 1260 to match the "
                         "22-asset 63dlong walk-forward (5y initial train, ~26 folds).")
    ap.add_argument("--steps", default="data,config,predict,bl,eval,report",
                    help="Comma-separated subset of pipeline steps to run.")
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]

    cfg_path = THIS / f"config_{args.horizon}d_hpo_{args.universe.lower()}.yaml"

    if "data" in steps:
        step_data(args.universe, args.start, args.end, args.horizon)
    if "config" in steps:
        cfg_path = step_config(args.universe, args.horizon, args.train_frac,
                                initial_train_days=args.initial_train_days)
    if "predict" in steps:
        step_predict(cfg_path)
    if "bl" in steps:
        step_bl(cfg_path, use_tv=True)
    if "eval" in steps:
        step_eval(cfg_path)
    if "report" in steps:
        step_report(args.universe, args.horizon)


if __name__ == "__main__":
    main()
