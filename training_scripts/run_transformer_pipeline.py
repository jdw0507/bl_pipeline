from __future__ import annotations

"""
new_try/run_transformer_pipeline.py
===================================
Pooled sequence Transformer on the expanding-window 5-fold setup.

Architecture:
  Input: (lookback=30) × 18 features + asset_id (categorical)
  Asset embedding (22 → d_model) added to mean-pooled encoder output
  Output: single scalar (5d return prediction)

Pooled across all 22 assets (one model per fold) — addresses the
data-limited per-asset DL problem noted in earlier experiments.
Trained with MSE, Adam, early stopping on last 15% of train period.

Same expanding 5-fold setup as run_expanding_pipeline.py:
  initial_train=2520 (10y), view=252, test=84, step=84 → 5 folds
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
from src.data.splitters import slice_by_split

from lgbm_predict import add_derived_features
from lgbm_feature_ablation import FEATURE_GROUPS, filter_features
from _bl_runner import run_bl
from run_expanding_pipeline import build_expanding_walk_forward_splits, quick_metrics


DATASET_PATH    = "bl_v3_dataset.csv"
TARGET_COL      = "target_5d"
EXCLUDE_GROUPS  = ["raw_macro", "mcap_weight", "conditional", "tech_ind",
                   "dpo", "log_ret", "ret_skew", "px_ma"]

INITIAL_TRAIN_DAYS = 2520
VIEW_BUILD_DAYS    = 252
TEST_DAYS          = 84
STEP_DAYS          = 84

# Transformer config
LOOKBACK     = 30
D_MODEL      = 64
N_HEADS      = 4
N_LAYERS     = 2
DROPOUT      = 0.20
BATCH_SIZE   = 256
MAX_EPOCHS   = 60
PATIENCE     = 8
LR           = 5e-4
WEIGHT_DECAY = 1e-5
SEED         = 42

OUT_DIR = THIS / "outputs" / "expanding" / "transformer_5fold"


class PooledTransformer(nn.Module):
    def __init__(self, n_features, n_assets, lookback=LOOKBACK,
                 d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 dropout=DROPOUT):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_embed  = nn.Parameter(torch.zeros(1, lookback, d_model))
        self.norm       = nn.LayerNorm(d_model)
        self.input_drop = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.asset_emb = nn.Embedding(n_assets, d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

    def forward(self, x_seq, asset_id):
        # x_seq: (B, T, F)  asset_id: (B,)
        x = self.input_proj(x_seq) + self.pos_embed
        x = self.input_drop(self.norm(x))
        x = self.encoder(x)              # (B, T, D)
        x = x.mean(dim=1)                # (B, D)
        a = self.asset_emb(asset_id)     # (B, D)
        h = torch.cat([x, a], dim=1)     # (B, 2D)
        return self.head(h).squeeze(-1)


def build_sequence_tensors(panel: pd.DataFrame, features: list[str], asset_codes: dict,
                            lookback: int):
    """
    For each (asset, date), build a (lookback, n_features) tensor of preceding
    feature rows. Returns dict[asset, date] -> (idx_in_tensor, valid_flag).

    For efficiency, computes per-asset sequence arrays once.
    """
    per_asset = {}
    panel = panel.sort_values(["asset", "date"]).reset_index(drop=True)
    for asset, g in panel.groupby("asset"):
        g = g.sort_values("date").reset_index(drop=True)
        X = g[features].values.astype(np.float32)
        # Fill NaN with column median over this asset's train (median is computed later globally; for now use 0)
        # We'll standardize per fold using train stats — fill NaN with 0 at the tensor level
        X = np.where(np.isnan(X), 0.0, X)
        dates = g["date"].values
        y = g[TARGET_COL].values.astype(np.float32)
        per_asset[asset] = {"X": X, "dates": dates, "y": y, "n": len(g)}
    return per_asset


def collect_fold_samples(per_asset, asset_codes, date_min, date_max, lookback):
    """For each (asset, date in [date_min, date_max]), gather (sequence, asset_id, target, asset_str, date)."""
    samples = []
    for asset, data in per_asset.items():
        a_id = asset_codes[asset]
        dates = pd.to_datetime(data["dates"])
        mask = (dates >= pd.Timestamp(date_min)) & (dates <= pd.Timestamp(date_max))
        valid_idx = np.where(mask)[0]
        for i in valid_idx:
            if i < lookback - 1: continue
            seq = data["X"][i - lookback + 1: i + 1]   # (lookback, F)
            tgt = data["y"][i]
            if np.isnan(tgt): continue
            samples.append((seq, a_id, tgt, asset, dates[i]))
    return samples


def to_tensors(samples, device, fit_stats=None):
    """samples → tensors. If fit_stats None, compute mean/std from samples (train); else apply provided stats."""
    if not samples:
        return None, None, None, None, None, fit_stats
    seqs = np.stack([s[0] for s in samples])          # (N, T, F)
    aids = np.array([s[1] for s in samples], dtype=np.int64)
    tgts = np.array([s[2] for s in samples], dtype=np.float32)
    metas_a = [s[3] for s in samples]
    metas_d = [s[4] for s in samples]

    if fit_stats is None:
        mu = seqs.reshape(-1, seqs.shape[-1]).mean(axis=0)
        std = seqs.reshape(-1, seqs.shape[-1]).std(axis=0)
        std = np.where(std == 0, 1.0, std)
        fit_stats = {"mu": mu, "std": std}

    seqs_norm = (seqs - fit_stats["mu"]) / fit_stats["std"]
    x = torch.tensor(seqs_norm, dtype=torch.float32, device=device)
    a = torch.tensor(aids,      dtype=torch.long,    device=device)
    y = torch.tensor(tgts,      dtype=torch.float32, device=device)
    return x, a, y, metas_a, metas_d, fit_stats


def train_one_fold(panel, fold_row, features, asset_codes, per_asset, device):
    """Train pooled Transformer on one fold's train slice (with internal val for early stop)."""
    n_features = len(features)
    n_assets = len(asset_codes)

    # train: model_train_start ~ model_train_end
    train_samples = collect_fold_samples(
        per_asset, asset_codes,
        fold_row["model_train_start"], fold_row["model_train_end"], LOOKBACK,
    )
    # Last 15% of train_samples (by date) as validation for early stopping
    train_samples = sorted(train_samples, key=lambda s: s[4])
    n_val = max(int(0.15 * len(train_samples)), 100)
    samp_tr = train_samples[:-n_val]
    samp_va = train_samples[-n_val:]

    X_tr, A_tr, Y_tr, _, _, stats = to_tensors(samp_tr, device, fit_stats=None)
    X_va, A_va, Y_va, _, _, _     = to_tensors(samp_va, device, fit_stats=stats)
    print(f"      train samples: {len(samp_tr)}, val: {len(samp_va)}")

    train_ds = TensorDataset(X_tr, A_tr, Y_tr)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    torch.manual_seed(SEED); np.random.seed(SEED)
    model = PooledTransformer(n_features, n_assets).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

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
        # val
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
    return model, stats, best_val


def predict_fold(model, panel, fold_row, split_name, per_asset, asset_codes, stats, device):
    """Run inference for one split (view_build or test) of one fold."""
    if split_name == "view_build":
        ds, de = fold_row["view_start"], fold_row["view_end"]
    else:
        ds, de = fold_row["test_start"], fold_row["test_end"]
    samples = collect_fold_samples(per_asset, asset_codes, ds, de, LOOKBACK)
    if not samples:
        return pd.DataFrame()
    X, A, Y, asset_strs, dates, _ = to_tensors(samples, device, fit_stats=stats)
    model.eval()
    with torch.no_grad():
        # Batch-wise inference to avoid OOM
        preds = []
        bs = 1024
        for i in range(0, len(X), bs):
            preds.append(model(X[i:i+bs], A[i:i+bs]).cpu().numpy())
    y_pred = np.concatenate(preds)
    return pd.DataFrame({
        "date":   pd.to_datetime(dates),
        "asset":  asset_strs,
        "y_pred": y_pred,
        "y_true": Y.cpu().numpy(),
    })


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    print("=" * 80)
    print("=== Pooled sequence Transformer (5-fold expanding) ===")
    print("=" * 80)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device: {device}")

    raw = load_final_clean_result(DATASET_PATH, date_col="Date")
    panel = build_asset_panel(
        raw, target_prefix="Return_5d_", target_name=TARGET_COL,
        include_shared=True, include_close=True, dropna_target=True,
    )
    panel = add_derived_features(panel)
    panel = panel.drop(columns=[c for c in ["close", "MarketCap_USD"] if c in panel.columns])

    all_features = get_feature_columns(panel, target_col=TARGET_COL, exclude_target_like=True)
    features_18 = filter_features(all_features, EXCLUDE_GROUPS)
    print(f"  features (18): {len(features_18)}")

    splits = build_expanding_walk_forward_splits(
        panel, INITIAL_TRAIN_DAYS, VIEW_BUILD_DAYS, TEST_DAYS, STEP_DAYS, date_col="date",
    )
    print(f"\n[INFO] splits: {len(splits)} folds")
    print(splits[["fold_id", "model_train_start", "model_train_end",
                  "view_start", "view_end", "test_start", "test_end", "n_model_train"]].to_string(index=False))

    assets = sorted(panel["asset"].unique())
    asset_codes = {a: i for i, a in enumerate(assets)}
    per_asset = build_sequence_tensors(panel, features_18, asset_codes, LOOKBACK)
    print(f"  per_asset sequences built")

    # Run all 5 folds
    all_rows = []
    for fi, sr in enumerate(splits.itertuples(index=False), start=1):
        fold_row = sr._asdict()
        print(f"\n--- Fold {fi}/5 (train={fold_row['n_model_train']}d) ---")
        t0 = time.time()
        model, stats, best_val = train_one_fold(
            panel, fold_row, features_18, asset_codes, per_asset, device,
        )
        train_dt = (time.time() - t0) / 60.0
        print(f"      best val MSE: {best_val:.6f}  (train {train_dt:.1f} min)")

        for split_name in ("view_build", "test"):
            df_p = predict_fold(model, panel, fold_row, split_name, per_asset, asset_codes, stats, device)
            if df_p.empty: continue
            df_p["model"]        = "PooledTransformer"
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

    per_pred = pd.concat(all_rows, ignore_index=True)
    per_pred.to_parquet(OUT_DIR / "per_prediction.parquet", index=False)
    print(f"\n[INFO] saved {len(per_pred)} rows")
    quick_metrics(per_pred, "Transformer")

    # BL backtest
    print(f"\n[INFO] BL backtest...")
    agg = run_bl(
        per_pred_path=OUT_DIR / "per_prediction.parquet",
        output_dir=OUT_DIR, run_name="transformer_5fold_expanding",
        horizon_days=5, rebalance_every_n_days=5,
        splits_override=splits,
    )
    print("\n" + "=" * 100)
    print("=== Transformer BL leaderboard ===")
    print("=" * 100)
    cols = ["strategy", "mean_sharpe_ratio", "mean_total_return",
            "mean_annualized_volatility", "mean_max_drawdown",
            "win_vs_benchmark_sharpe", "win_vs_benchmark_return"]
    cols = [c for c in cols if c in agg.columns]
    print(agg[cols].round(4).to_string(index=False))
    print(f"\n[INFO] Total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
