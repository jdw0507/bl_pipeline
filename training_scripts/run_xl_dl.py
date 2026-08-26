from __future__ import annotations

"""
new_try/run_xl_dl.py
====================
XL Pooled Transformer / PatchTST / TFT — push capacity further.

Size jump from "Large" config:
  d_model  128 → 256       (2×)
  n_heads    8 →   8       (same)
  n_layers   4 →   6       (1.5×)
  dropout 0.25 → 0.30      (more regularization for larger net)
  lr      3e-4 → 2e-4      (slower LR)
  max_epochs 80 → 100
  patience  12 →  15

Expected params: ~2M each (vs 836K Large, 85K Small).

If training time was 0.8 min/fold at Large, XL should be ~1.5-2 min/fold.
Still tractable: ~30-40 min total for 3 models × 5 folds + BL backtests.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS.parent))
sys.path.insert(0, str(THIS))

from src.data.csv_adapter import (
    load_final_clean_result, build_asset_panel, get_feature_columns,
)
from lgbm_predict import add_derived_features
from lgbm_feature_ablation import FEATURE_GROUPS, filter_features
from _bl_runner import run_bl
from run_expanding_pipeline import build_expanding_walk_forward_splits, quick_metrics
from run_transformer_pipeline import (
    build_sequence_tensors, collect_fold_samples, to_tensors,
    PooledTransformer,
)
from run_patchtst_tft import PooledPatchTST, PooledTFT


DATASET_PATH    = "bl_v3_dataset.csv"
TARGET_COL      = "target_5d"
EXCLUDE_GROUPS  = ["raw_macro", "mcap_weight", "conditional", "tech_ind",
                   "dpo", "log_ret", "ret_skew", "px_ma"]

INITIAL_TRAIN_DAYS = 2520
VIEW_BUILD_DAYS    = 252
TEST_DAYS          = 84
STEP_DAYS          = 84
LOOKBACK    = 30

# XL config
D_MODEL    = 256
N_HEADS    = 8
N_LAYERS   = 6
DROPOUT    = 0.30
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE   = 15
LR         = 2e-4
WEIGHT_DECAY = 1e-5
SEED       = 42

OUT_BASE = THIS / "outputs" / "expanding"


def make_xl_transformer(n_features, n_assets):
    return PooledTransformer(
        n_features, n_assets, lookback=LOOKBACK,
        d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS, dropout=DROPOUT,
    )


def make_xl_patchtst(n_features, n_assets):
    return PooledPatchTST(
        n_features, n_assets, lookback=LOOKBACK,
        patch_len=5, stride=5,
        d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS, dropout=DROPOUT,
    )


def make_xl_tft(n_features, n_assets):
    return PooledTFT(
        n_features, n_assets, lookback=LOOKBACK,
        d_model=D_MODEL, n_heads=N_HEADS, dropout=DROPOUT,
    )


def train_model(make_model, name, panel, splits, features, asset_codes, per_asset, device):
    n_features = len(features); n_assets = len(asset_codes)
    all_rows = []

    for fi, sr in enumerate(splits.itertuples(index=False), start=1):
        fold_row = sr._asdict()
        print(f"  --- {name} Fold {fi}/{len(splits)} (train={fold_row['n_model_train']}d) ---")
        t0 = time.time()

        train_samples = collect_fold_samples(per_asset, asset_codes,
            fold_row["model_train_start"], fold_row["model_train_end"], LOOKBACK)
        train_samples = sorted(train_samples, key=lambda s: s[4])
        n_val = max(int(0.15 * len(train_samples)), 100)
        samp_tr = train_samples[:-n_val]
        samp_va = train_samples[-n_val:]
        X_tr, A_tr, Y_tr, _, _, stats = to_tensors(samp_tr, device, fit_stats=None)
        X_va, A_va, Y_va, _, _, _     = to_tensors(samp_va, device, fit_stats=stats)

        torch.manual_seed(SEED); np.random.seed(SEED)
        model = make_model(n_features, n_assets).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        loss_fn = nn.MSELoss()

        train_ds = TensorDataset(X_tr, A_tr, Y_tr)
        train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        best_val = float("inf"); best_state = None; no_imp = 0
        for epoch in range(MAX_EPOCHS):
            model.train()
            for xb, ab, yb in train_dl:
                opt.zero_grad()
                pred = model(xb, ab)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                v_pred = model(X_va, A_va)
                v_loss = loss_fn(v_pred, Y_va).item()
            if v_loss < best_val - 1e-7:
                best_val = v_loss; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= PATIENCE: break
        if best_state is not None:
            model.load_state_dict(best_state)
        print(f"      params={n_params/1e6:.2f}M  best val MSE: {best_val:.6f}  "
              f"(train {(time.time()-t0)/60:.1f} min)")

        for split_name in ("view_build", "test"):
            if split_name == "view_build":
                ds, de = fold_row["view_start"], fold_row["view_end"]
            else:
                ds, de = fold_row["test_start"], fold_row["test_end"]
            samples = collect_fold_samples(per_asset, asset_codes, ds, de, LOOKBACK)
            if not samples: continue
            X, A, Y, asset_strs, dates, _ = to_tensors(samples, device, fit_stats=stats)
            model.eval()
            with torch.no_grad():
                preds = []
                bs = 1024
                for i in range(0, len(X), bs):
                    preds.append(model(X[i:i+bs], A[i:i+bs]).cpu().numpy())
            y_pred = np.concatenate(preds)
            df_p = pd.DataFrame({
                "date": pd.to_datetime(dates), "asset": asset_strs,
                "y_pred": y_pred, "y_true": Y.cpu().numpy(),
            })
            df_p["model"]        = name
            df_p["valid_pair"]   = df_p["y_true"].notna() & df_p["y_pred"].notna()
            df_p["error"]        = np.where(df_p["valid_pair"], df_p["y_pred"] - df_p["y_true"], np.nan)
            df_p["abs_error"]    = np.where(df_p["valid_pair"], np.abs(df_p["error"]), np.nan)
            df_p["sq_error"]     = np.where(df_p["valid_pair"], df_p["error"] ** 2, np.nan)
            df_p["true_sign"]    = np.where(df_p["valid_pair"], np.sign(df_p["y_true"]), np.nan)
            df_p["pred_sign"]    = np.where(df_p["valid_pair"], np.sign(df_p["y_pred"]), np.nan)
            df_p["correct_sign"] = np.where(df_p["valid_pair"], df_p["true_sign"] == df_p["pred_sign"], np.nan)
            df_p["fold_id"]          = fold_row["fold_id"]
            df_p["evaluation_split"] = split_name
            all_rows.append(df_p)
    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


def main():
    t_total = time.time()
    OUT_BASE.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device: {device}")
    print(f"[CONFIG] XL: d_model={D_MODEL}, n_heads={N_HEADS}, n_layers={N_LAYERS}, "
          f"dropout={DROPOUT}, lr={LR}, max_epochs={MAX_EPOCHS}, patience={PATIENCE}")

    raw = load_final_clean_result(DATASET_PATH, date_col="Date")
    panel = build_asset_panel(
        raw, target_prefix="Return_5d_", target_name=TARGET_COL,
        include_shared=True, include_close=True, dropna_target=True,
    )
    panel = add_derived_features(panel)
    panel = panel.drop(columns=[c for c in ["close", "MarketCap_USD"] if c in panel.columns])

    all_features = get_feature_columns(panel, target_col=TARGET_COL, exclude_target_like=True)
    features_18 = filter_features(all_features, EXCLUDE_GROUPS)

    splits = build_expanding_walk_forward_splits(
        panel, INITIAL_TRAIN_DAYS, VIEW_BUILD_DAYS, TEST_DAYS, STEP_DAYS, date_col="date",
    )
    print(f"[INFO] features={len(features_18)}, splits={len(splits)}")

    assets = sorted(panel["asset"].unique())
    asset_codes = {a: i for i, a in enumerate(assets)}
    per_asset = build_sequence_tensors(panel, features_18, asset_codes, LOOKBACK)

    summaries = []
    for make_fn, name in [
        (make_xl_transformer, "Transformer_XL"),
        (make_xl_patchtst,    "PatchTST_XL"),
        (make_xl_tft,         "TFT_XL"),
    ]:
        out_dir = OUT_BASE / f"{name.lower()}_5fold"
        out_dir.mkdir(parents=True, exist_ok=True)
        parq = out_dir / "per_prediction.parquet"

        if parq.exists():
            print(f"\n[SKIP] {name} cached")
            per_pred = pd.read_parquet(parq)
        else:
            print(f"\n=== Training {name} ===")
            t0 = time.time()
            per_pred = train_model(make_fn, name, panel, splits, features_18,
                                    asset_codes, per_asset, device)
            print(f"  {name} done in {(time.time()-t0)/60:.1f} min")
            per_pred.to_parquet(parq, index=False)
        quick_metrics(per_pred, name)

        print(f"\n[INFO] BL backtest for {name}...")
        agg = run_bl(
            per_pred_path=parq, output_dir=out_dir, run_name=f"{name.lower()}_5fold",
            horizon_days=5, rebalance_every_n_days=5,
            splits_override=splits,
        )
        agg["model"] = name
        summaries.append(agg)

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(OUT_BASE / "xl_dl_compare.csv", index=False)

    print("\n" + "=" * 100)
    print("=== XL DL models — BL leaderboard ===")
    print("=" * 100)
    cols = ["model", "strategy", "mean_sharpe_ratio", "mean_total_return",
            "mean_annualized_volatility", "mean_max_drawdown"]
    cols = [c for c in cols if c in combined.columns]
    print(combined[cols].round(4).to_string(index=False))
    print(f"\n[INFO] total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
