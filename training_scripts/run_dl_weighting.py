from __future__ import annotations

"""
new_try/run_dl_weighting.py
===========================
Compare 5 ensemble weighting schemes for the 3 Large DL models
(Transformer_L + PatchTST_L + TFT_L).

All weights are derived from VIEW_BUILD only (OOS for base, never test).

Weighting schemes:
  1. Equal           1/3 each (baseline)
  2. InvNRMSE        w_i ∝ 1 / NRMSE_i_view
  3. SignAcc-softmax w_i ∝ softmax(sign_acc_view * temp)
  4. InvMAE          w_i ∝ 1 / MAE_view
  5. Grid-optimal    search 11-point simplex grid minimizing view_build NRMSE

Each scheme: build weighted ensemble per_prediction parquet + run BL backtest.
"""

import json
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


MODELS = [
    ("Transformer_L", THIS / "outputs" / "expanding" / "transformer_l_5fold" / "per_prediction.parquet"),
    ("PatchTST_L",    THIS / "outputs" / "expanding" / "patchtst_l_5fold"    / "per_prediction.parquet"),
    ("TFT_L",         THIS / "outputs" / "expanding" / "tft_l_5fold"         / "per_prediction.parquet"),
]

OUT_BASE = THIS / "outputs" / "expanding" / "weighting"

INITIAL_TRAIN_DAYS = 2520
VIEW_BUILD_DAYS    = 252
TEST_DAYS          = 84
STEP_DAYS          = 84


def view_build_metrics(df: pd.DataFrame) -> dict:
    """Per-asset NRMSE + MAE + sign_acc on view_build slice."""
    view = df[(df["evaluation_split"] == "view_build") & df["valid_pair"].fillna(False)].copy()
    nrmse_per_asset = []
    for asset, g in view.groupby("asset"):
        r = float(g["y_true"].max() - g["y_true"].min())
        if r > 0: nrmse_per_asset.append(float(np.sqrt(g["sq_error"].mean())) / r)
    return {
        "nrmse":    float(np.mean(nrmse_per_asset)) if nrmse_per_asset else np.nan,
        "mae":      float(view["abs_error"].mean()),
        "sign_acc": float(view["correct_sign"].mean()),
    }


def build_weighted_ensemble(parqs: list[Path], weights: list[float], name: str) -> pd.DataFrame:
    assert abs(sum(weights) - 1.0) < 1e-6
    keys = ["date", "asset", "fold_id", "evaluation_split"]
    dfs = [pd.read_parquet(p) for p in parqs]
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


def grid_search_weights(parqs: list[Path], n_grid: int = 10) -> tuple[list[float], float]:
    """11-point simplex grid (0 .. 1 step 0.1) → pick weights minimizing view_build NRMSE."""
    # Pre-load and merge predictions once for speed
    keys = ["date", "asset", "fold_id", "evaluation_split"]
    dfs = []
    for p in parqs:
        d = pd.read_parquet(p)
        d["date"] = pd.to_datetime(d["date"])
        dfs.append(d[keys + ["y_pred", "y_true"]])

    m = dfs[0].rename(columns={"y_pred": "y0"})
    for i, d in enumerate(dfs[1:], start=1):
        m = m.merge(d[keys + ["y_pred"]].rename(columns={"y_pred": f"y{i}"}), on=keys, how="inner")
    # View_build only
    mv = m[m["evaluation_split"] == "view_build"].copy()
    mv = mv.dropna(subset=["y_true", "y0", "y1", "y2"])

    best_score = float("inf"); best_w = None
    grid = []
    for i in range(n_grid + 1):
        for j in range(n_grid + 1 - i):
            k = n_grid - i - j
            if k < 0: continue
            grid.append((i / n_grid, j / n_grid, k / n_grid))

    for w in grid:
        y_ens = w[0] * mv["y0"] + w[1] * mv["y1"] + w[2] * mv["y2"]
        err = y_ens - mv["y_true"]
        # per-asset NRMSE
        mv["sq"] = err ** 2
        nrmse_list = []
        for asset, g in mv.groupby("asset"):
            r = float(g["y_true"].max() - g["y_true"].min())
            if r > 0:
                nrmse_list.append(float(np.sqrt(g["sq"].mean())) / r)
        score = float(np.mean(nrmse_list)) if nrmse_list else float("inf")
        if score < best_score:
            best_score = score; best_w = w
    return list(best_w), best_score


def normalize(arr: list[float]) -> list[float]:
    s = sum(arr)
    return [x / s for x in arr]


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

    # Compute per-model view-build metrics
    print("=" * 80)
    print("=== Per-model VIEW_BUILD metrics ===")
    print("=" * 80)
    model_metrics = {}
    parqs = []
    for name, parq in MODELS:
        df = pd.read_parquet(parq)
        m = view_build_metrics(df)
        model_metrics[name] = m
        parqs.append(parq)
        print(f"  {name}:  NRMSE={m['nrmse']:.4f}  MAE={m['mae']:.4f}  sign_acc={m['sign_acc']:.4f}")

    # Define weighting schemes
    schemes = {}
    schemes["equal"]    = [1/3, 1/3, 1/3]
    schemes["inv_nrmse"] = normalize([1.0 / model_metrics[n]["nrmse"] for n, _ in MODELS])
    schemes["inv_mae"]   = normalize([1.0 / model_metrics[n]["mae"]   for n, _ in MODELS])

    # sign_acc-softmax with temperature
    sa = np.array([model_metrics[n]["sign_acc"] for n, _ in MODELS])
    temp = 50.0     # high temp → close to argmax weighting
    exp_sa = np.exp(temp * (sa - sa.max()))
    schemes["signacc_softmax"] = list(exp_sa / exp_sa.sum())

    # Grid search optimal weights on view_build NRMSE
    print("\n  searching grid for optimal weights (minimize view_build NRMSE)...")
    best_w, best_score = grid_search_weights(parqs, n_grid=10)
    schemes["grid_optimal"] = best_w
    print(f"  grid_optimal: {[f'{x:.3f}' for x in best_w]}  view_NRMSE={best_score:.4f}")

    print("\n=== Weighting schemes ===")
    print(f"  {'Scheme':<20}{'Transformer_L':<16}{'PatchTST_L':<14}{'TFT_L':<10}")
    for sc, w in schemes.items():
        print(f"  {sc:<20}{w[0]:<16.4f}{w[1]:<14.4f}{w[2]:<10.4f}")

    # For each scheme: build ensemble, BL backtest
    summaries = []
    for sc, w in schemes.items():
        print(f"\n--- Scheme: {sc} ---")
        out_dir = OUT_BASE / sc
        out_dir.mkdir(parents=True, exist_ok=True)
        parq = out_dir / "per_prediction.parquet"
        if parq.exists():
            ens = pd.read_parquet(parq)
        else:
            ens = build_weighted_ensemble(parqs, w, f"Ens_{sc}")
            ens.to_parquet(parq, index=False)
        quick_metrics(ens, sc)

        agg = run_bl(per_pred_path=parq, output_dir=out_dir, run_name=f"ens_{sc}",
                      horizon_days=5, rebalance_every_n_days=5, splits_override=splits)
        agg["scheme"] = sc
        agg["weights"] = json.dumps([round(x, 3) for x in w])
        summaries.append(agg)

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(OUT_BASE / "weighting_compare.csv", index=False)

    print("\n" + "=" * 100)
    print("=== Weighting schemes — BL leaderboard (sorted by Sharpe desc) ===")
    print("=" * 100)
    # Filter to view strategies only (skip NoView which is same across schemes)
    view_only = combined[combined["strategy"].str.startswith("Dyn_assetIC")].copy()
    view_only = view_only.sort_values("mean_sharpe_ratio", ascending=False)
    cols = ["scheme", "weights", "strategy", "mean_sharpe_ratio", "mean_total_return",
            "mean_annualized_volatility", "mean_max_drawdown"]
    cols = [c for c in cols if c in view_only.columns]
    print(view_only[cols].round(4).to_string(index=False))
    print(f"\n[INFO] total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
