from __future__ import annotations

"""
new_try/run_dl_ensemble.py
==========================
Ensemble of three large DL models (Transformer_L, PatchTST_L, TFT_L) on the
expanding 5-fold setup.

Variants:
  1. Equal 1/3 average (3-way ensemble)
  2. Equal 1/4 average with LGB+CB added (4-way ensemble)

All predictions already exist from earlier runs — this script just merges
+ runs BL backtests.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS.parent))
sys.path.insert(0, str(THIS))

from _bl_runner import run_bl
from run_expanding_pipeline import build_expanding_walk_forward_splits, quick_metrics
from src.data.csv_adapter import load_final_clean_result, build_asset_panel


PARQ_TRANSFORMER_L = THIS / "outputs" / "expanding" / "transformer_l_5fold" / "per_prediction.parquet"
PARQ_PATCHTST_L    = THIS / "outputs" / "expanding" / "patchtst_l_5fold"    / "per_prediction.parquet"
PARQ_TFT_L         = THIS / "outputs" / "expanding" / "tft_l_5fold"         / "per_prediction.parquet"
# LGB+CB ensemble on expanding 5-fold:
PARQ_LGB_CB_ENS    = THIS / "outputs" / "expanding" / "optA_5fold_test84"   / "per_prediction_ens.parquet"

OUT_BASE = THIS / "outputs" / "expanding"

INITIAL_TRAIN_DAYS = 2520
VIEW_BUILD_DAYS    = 252
TEST_DAYS          = 84
STEP_DAYS          = 84


def make_avg_ensemble(parqs: list, weights: list[float], name: str) -> pd.DataFrame:
    """Average predictions across multiple parquets with given weights (sum to 1)."""
    assert abs(sum(weights) - 1.0) < 1e-6
    keys = ["date", "asset", "fold_id", "evaluation_split"]
    dfs = [pd.read_parquet(p) for p in parqs]
    # Take first as base
    base = dfs[0][keys + ["y_pred", "y_true"]].copy()
    base["date"] = pd.to_datetime(base["date"])
    base["y_pred_ens"] = weights[0] * base["y_pred"]
    base = base.drop(columns=["y_pred"])

    for w, df in zip(weights[1:], dfs[1:]):
        df = df[keys + ["y_pred"]].copy()
        df["date"] = pd.to_datetime(df["date"])
        base = base.merge(df, on=keys, how="inner")
        base["y_pred_ens"] = base["y_pred_ens"] + w * base["y_pred"]
        base = base.drop(columns=["y_pred"])
    base = base.rename(columns={"y_pred_ens": "y_pred"})

    base["model"]        = name
    base["valid_pair"]   = base["y_true"].notna() & base["y_pred"].notna()
    base["error"]        = np.where(base["valid_pair"], base["y_pred"] - base["y_true"], np.nan)
    base["abs_error"]    = np.where(base["valid_pair"], np.abs(base["error"]), np.nan)
    base["sq_error"]     = np.where(base["valid_pair"], base["error"] ** 2, np.nan)
    base["true_sign"]    = np.where(base["valid_pair"], np.sign(base["y_true"]), np.nan)
    base["pred_sign"]    = np.where(base["valid_pair"], np.sign(base["y_pred"]), np.nan)
    base["correct_sign"] = np.where(base["valid_pair"], base["true_sign"] == base["pred_sign"], np.nan)
    return base


def main():
    t_total = time.time()

    # Need splits for BL backtest
    raw = load_final_clean_result("bl_v3_dataset.csv", date_col="Date")
    panel = build_asset_panel(raw, target_prefix="Return_5d_", target_name="target_5d",
                               include_shared=False, include_close=False, dropna_target=True)
    splits = build_expanding_walk_forward_splits(
        panel, INITIAL_TRAIN_DAYS, VIEW_BUILD_DAYS, TEST_DAYS, STEP_DAYS, date_col="date",
    )
    print(f"[INFO] splits: {len(splits)}")

    summaries = []

    # Ensemble 1: 3-way DL (Transformer_L + PatchTST_L + TFT_L)
    print("\n=== 3-way DL ensemble (Transformer_L + PatchTST_L + TFT_L) ===")
    out_dir = OUT_BASE / "ens_3way_dl"
    out_dir.mkdir(parents=True, exist_ok=True)
    parq_3 = out_dir / "per_prediction.parquet"
    if not parq_3.exists():
        ens3 = make_avg_ensemble(
            [PARQ_TRANSFORMER_L, PARQ_PATCHTST_L, PARQ_TFT_L],
            [1/3, 1/3, 1/3],
            name="Ens_3way_DL_L",
        )
        ens3.to_parquet(parq_3, index=False)
        print(f"  saved {len(ens3)} rows")
    else:
        ens3 = pd.read_parquet(parq_3)
    quick_metrics(ens3, "3-way DL ens")

    agg = run_bl(per_pred_path=parq_3, output_dir=out_dir, run_name="ens_3way_dl",
                  horizon_days=5, rebalance_every_n_days=5, splits_override=splits)
    agg["model"] = "Ens_3way_DL_L"
    summaries.append(agg)

    # Ensemble 2: 4-way (3 DL + LGB+CB)
    if PARQ_LGB_CB_ENS.exists():
        print("\n=== 4-way ensemble (3 DL + LGB+CB) ===")
        out_dir = OUT_BASE / "ens_4way_dl_gbm"
        out_dir.mkdir(parents=True, exist_ok=True)
        parq_4 = out_dir / "per_prediction.parquet"
        if not parq_4.exists():
            ens4 = make_avg_ensemble(
                [PARQ_TRANSFORMER_L, PARQ_PATCHTST_L, PARQ_TFT_L, PARQ_LGB_CB_ENS],
                [0.25, 0.25, 0.25, 0.25],
                name="Ens_4way_DL_LGBCB",
            )
            ens4.to_parquet(parq_4, index=False)
            print(f"  saved {len(ens4)} rows")
        else:
            ens4 = pd.read_parquet(parq_4)
        quick_metrics(ens4, "4-way ens (DL+LGB+CB)")
        agg = run_bl(per_pred_path=parq_4, output_dir=out_dir, run_name="ens_4way_dl_gbm",
                      horizon_days=5, rebalance_every_n_days=5, splits_override=splits)
        agg["model"] = "Ens_4way_DL_LGBCB"
        summaries.append(agg)

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(OUT_BASE / "ensemble_compare.csv", index=False)

    print("\n" + "=" * 100)
    print("=== Ensemble BL leaderboard ===")
    print("=" * 100)
    cols = ["model", "strategy", "mean_sharpe_ratio", "mean_total_return",
            "mean_annualized_volatility", "mean_max_drawdown"]
    cols = [c for c in cols if c in combined.columns]
    print(combined[cols].round(4).to_string(index=False))
    print(f"\n[INFO] total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
