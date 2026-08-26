from __future__ import annotations

"""
new_try/run_diverse_dl.py
=========================
Train 3 architecturally DIVERSE DL models on expanding 5-fold pooled setup:
  - PooledLSTM      (recurrent backbone)
  - PooledCNN1D     (local convolution backbone)
  - PooledMLP       (time-aggregated tabular feedforward)

These complement the 3 attention-based models (Transformer_L, PatchTST_L,
TFT_L). The hope: heterogeneous architectures → diverse prediction patterns
→ Ridge meta-learner can extract meaningful weights (which it could NOT do
with the 3 attention-only ensemble due to multicollinearity).

Each new model trained at "Large" capacity (d_model=128, ~500K-1M params,
matching the Transformer_L scale).

Then runs:
  - 6-way equal ensemble (1/6 each)
  - 6-way Ridge meta (per-asset)
  - 6-way Ridge meta (global)
+ BL backtests with Dyn_assetIC + bound 0.10.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import Ridge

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
)


DATASET_PATH    = "bl_v3_dataset.csv"
TARGET_COL      = "target_5d"
EXCLUDE_GROUPS  = ["raw_macro", "mcap_weight", "conditional", "tech_ind",
                   "dpo", "log_ret", "ret_skew", "px_ma"]

INITIAL_TRAIN_DAYS = 2520
VIEW_BUILD_DAYS    = 252
TEST_DAYS          = 84
STEP_DAYS          = 84
LOOKBACK    = 30

# Large config (same as run_large_dl.py)
D_MODEL    = 128
N_LAYERS   = 4         # used by LSTM (recurrent layers)
DROPOUT    = 0.25
BATCH_SIZE = 256
MAX_EPOCHS = 80
PATIENCE   = 12
LR         = 3e-4
WEIGHT_DECAY = 1e-5
SEED       = 42

EXISTING = [
    ("Transformer_L", THIS / "outputs" / "expanding" / "transformer_l_5fold" / "per_prediction.parquet"),
    ("PatchTST_L",    THIS / "outputs" / "expanding" / "patchtst_l_5fold"    / "per_prediction.parquet"),
    ("TFT_L",         THIS / "outputs" / "expanding" / "tft_l_5fold"         / "per_prediction.parquet"),
]
OUT_BASE = THIS / "outputs" / "expanding"


# =============================================================================
# New DL models (diverse architectures)
# =============================================================================
class PooledLSTM(nn.Module):
    def __init__(self, n_features, n_assets, lookback=LOOKBACK,
                 d_model=D_MODEL, n_layers=2, dropout=DROPOUT):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.asset_emb = nn.Embedding(n_assets, d_model)
        # LSTM with 2 layers (recurrent depth) — typical strong recurrent baseline
        self.lstm = nn.LSTM(d_model, d_model, num_layers=n_layers,
                             batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_seq, asset_id):
        h = self.input_proj(x_seq)                       # (B, T, d)
        a_emb = self.asset_emb(asset_id).unsqueeze(1)    # (B, 1, d)
        h = h + a_emb
        lstm_out, _ = self.lstm(h)                       # (B, T, d)
        h = self.norm(lstm_out[:, -1])                   # last timestep
        h_cat = torch.cat([h, a_emb.squeeze(1)], dim=-1)
        return self.head(h_cat).squeeze(-1)


class PooledCNN1D(nn.Module):
    def __init__(self, n_features, n_assets, lookback=LOOKBACK,
                 d_model=D_MODEL, dropout=DROPOUT):
        super().__init__()
        self.asset_emb = nn.Embedding(n_assets, d_model)
        # Stack of 1D convolutions with kernel sizes 3, 5, 3
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, d_model // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm1d(d_model // 2),
            nn.Dropout(dropout),
            nn.Conv1d(d_model // 2, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.BatchNorm1d(d_model),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm1d(d_model),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_seq, asset_id):
        h = x_seq.transpose(1, 2)            # (B, F, T)
        h = self.conv(h)                     # (B, d, T)
        h = h.mean(dim=-1)                   # global avg pool → (B, d)
        a_emb = self.asset_emb(asset_id)
        h_cat = torch.cat([h, a_emb], dim=-1)
        return self.head(h_cat).squeeze(-1)


class PooledMLP(nn.Module):
    """
    Time-aggregated tabular MLP. Computes 3 statistics over the lookback
    sequence (mean, std, last) for each feature, then feeds 3F features
    through a deep MLP. Completely different from sequence models.
    """
    def __init__(self, n_features, n_assets, lookback=LOOKBACK,
                 d_model=D_MODEL, dropout=DROPOUT):
        super().__init__()
        self.asset_emb = nn.Embedding(n_assets, d_model)
        in_dim = 3 * n_features
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_seq, asset_id):
        # x_seq: (B, T, F)
        mean_x = x_seq.mean(dim=1)
        std_x  = x_seq.std(dim=1)
        last_x = x_seq[:, -1, :]
        feat = torch.cat([mean_x, std_x, last_x], dim=-1)
        h = self.mlp(feat)
        a_emb = self.asset_emb(asset_id)
        h_cat = torch.cat([h, a_emb], dim=-1)
        return self.head(h_cat).squeeze(-1)


# =============================================================================
# Training (shared)
# =============================================================================
def train_one_model(make_model, name, splits, features, asset_codes, per_asset, device):
    n_features = len(features); n_assets = len(asset_codes)
    all_rows = []
    for fi, sr in enumerate(splits.itertuples(index=False), start=1):
        fold_row = sr._asdict()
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

        train_dl = DataLoader(TensorDataset(X_tr, A_tr, Y_tr),
                               batch_size=BATCH_SIZE, shuffle=True)
        best_val = float("inf"); best_state = None; no_imp = 0
        for epoch in range(MAX_EPOCHS):
            model.train()
            for xb, ab, yb in train_dl:
                opt.zero_grad()
                loss = loss_fn(model(xb, ab), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                v_loss = loss_fn(model(X_va, A_va), Y_va).item()
            if v_loss < best_val - 1e-7:
                best_val = v_loss; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= PATIENCE: break
        if best_state is not None:
            model.load_state_dict(best_state)
        print(f"  [{name} fold {fi}/{len(splits)}] params={n_params/1e3:.0f}K  "
              f"val MSE: {best_val:.6f}  ({(time.time()-t0)/60:.1f} min)")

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
                for i in range(0, len(X), 1024):
                    preds.append(model(X[i:i+1024], A[i:i+1024]).cpu().numpy())
            y_pred = np.concatenate(preds)
            df = pd.DataFrame({
                "date": pd.to_datetime(dates), "asset": asset_strs,
                "y_pred": y_pred, "y_true": Y.cpu().numpy(),
            })
            df["model"] = name
            df["valid_pair"]   = df["y_true"].notna() & df["y_pred"].notna()
            df["error"]        = np.where(df["valid_pair"], df["y_pred"] - df["y_true"], np.nan)
            df["abs_error"]    = np.where(df["valid_pair"], np.abs(df["error"]), np.nan)
            df["sq_error"]     = np.where(df["valid_pair"], df["error"] ** 2, np.nan)
            df["true_sign"]    = np.where(df["valid_pair"], np.sign(df["y_true"]), np.nan)
            df["pred_sign"]    = np.where(df["valid_pair"], np.sign(df["y_pred"]), np.nan)
            df["correct_sign"] = np.where(df["valid_pair"], df["true_sign"] == df["pred_sign"], np.nan)
            df["fold_id"]          = fold_row["fold_id"]
            df["evaluation_split"] = split_name
            all_rows.append(df)
    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


# =============================================================================
# Ensemble helpers
# =============================================================================
def merge_n(parqs):
    keys = ["date", "asset", "fold_id", "evaluation_split"]
    dfs = [pd.read_parquet(p) for p in parqs]
    for d in dfs: d["date"] = pd.to_datetime(d["date"])
    m = dfs[0][keys + ["y_pred", "y_true"]].rename(columns={"y_pred": "y0"})
    for i, d in enumerate(dfs[1:], start=1):
        m = m.merge(d[keys + ["y_pred"]].rename(columns={"y_pred": f"y{i}"}), on=keys, how="inner")
    return m


def build_weighted(merged, weights, name, n_models):
    feat_cols = [f"y{i}" for i in range(n_models)]
    out = merged.copy()
    out["y_pred"] = sum(w * out[c] for w, c in zip(weights, feat_cols))
    out["model"]  = name
    out["valid_pair"]   = out["y_true"].notna() & out["y_pred"].notna()
    out["error"]        = np.where(out["valid_pair"], out["y_pred"] - out["y_true"], np.nan)
    out["abs_error"]    = np.where(out["valid_pair"], np.abs(out["error"]), np.nan)
    out["sq_error"]     = np.where(out["valid_pair"], out["error"] ** 2, np.nan)
    out["true_sign"]    = np.where(out["valid_pair"], np.sign(out["y_true"]), np.nan)
    out["pred_sign"]    = np.where(out["valid_pair"], np.sign(out["y_pred"]), np.nan)
    out["correct_sign"] = np.where(out["valid_pair"], out["true_sign"] == out["pred_sign"], np.nan)
    return out[["date", "asset", "fold_id", "evaluation_split", "y_pred", "y_true",
                "model", "valid_pair", "error", "abs_error", "sq_error",
                "true_sign", "pred_sign", "correct_sign"]]


def ridge_per_asset(merged, alpha, n_models, name):
    feat_cols = [f"y{i}" for i in range(n_models)]
    out_rows, w_records = [], []
    for (fid, asset), g in merged.groupby(["fold_id", "asset"]):
        view = g[(g["evaluation_split"] == "view_build")].dropna(subset=feat_cols + ["y_true"])
        if len(view) < 30: continue
        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(view[feat_cols].values, view["y_true"].values)
        w_records.append({"fold_id": int(fid), "asset": asset, "intercept": float(ridge.intercept_),
                          **{f"w_{i}": float(ridge.coef_[i]) for i in range(n_models)}})
        for sp in ("view_build", "test"):
            sub = g[g["evaluation_split"] == sp].dropna(subset=feat_cols)
            if len(sub) == 0: continue
            y_pred = ridge.predict(sub[feat_cols].values)
            df = pd.DataFrame({"date": sub["date"].values, "asset": asset,
                                "y_pred": y_pred, "y_true": sub["y_true"].values})
            df["fold_id"] = fid; df["evaluation_split"] = sp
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
    return out, w_records


def ridge_global(merged, alpha, n_models, name):
    feat_cols = [f"y{i}" for i in range(n_models)]
    out_rows, w_records = [], []
    for fid, g in merged.groupby("fold_id"):
        view = g[(g["evaluation_split"] == "view_build")].dropna(subset=feat_cols + ["y_true"])
        if len(view) < 100: continue
        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(view[feat_cols].values, view["y_true"].values)
        w_records.append({"fold_id": int(fid), "intercept": float(ridge.intercept_),
                          **{f"w_{i}": float(ridge.coef_[i]) for i in range(n_models)}})
        for sp in ("view_build", "test"):
            sub = g[g["evaluation_split"] == sp].dropna(subset=feat_cols)
            if len(sub) == 0: continue
            y_pred = ridge.predict(sub[feat_cols].values)
            df = pd.DataFrame({"date": sub["date"].values, "asset": sub["asset"].values,
                                "y_pred": y_pred, "y_true": sub["y_true"].values})
            df["fold_id"] = fid; df["evaluation_split"] = sp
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
    return out, w_records


# =============================================================================
# Main
# =============================================================================
def main():
    t_total = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device: {device}")

    raw = load_final_clean_result(DATASET_PATH, date_col="Date")
    panel = build_asset_panel(raw, target_prefix="Return_5d_", target_name=TARGET_COL,
                               include_shared=True, include_close=True, dropna_target=True)
    panel = add_derived_features(panel)
    panel = panel.drop(columns=[c for c in ["close", "MarketCap_USD"] if c in panel.columns])
    all_features = get_feature_columns(panel, target_col=TARGET_COL, exclude_target_like=True)
    features_18 = filter_features(all_features, EXCLUDE_GROUPS)

    splits = build_expanding_walk_forward_splits(
        panel, INITIAL_TRAIN_DAYS, VIEW_BUILD_DAYS, TEST_DAYS, STEP_DAYS, date_col="date",
    )
    assets = sorted(panel["asset"].unique())
    asset_codes = {a: i for i, a in enumerate(assets)}
    per_asset = build_sequence_tensors(panel, features_18, asset_codes, LOOKBACK)

    # 1. Train 3 new diverse models
    new_models = [
        ("LSTM_L",   PooledLSTM),
        ("CNN1D_L",  PooledCNN1D),
        ("MLP_L",    PooledMLP),
    ]
    new_parqs = []
    for name, cls in new_models:
        out_dir = OUT_BASE / f"{name.lower()}_5fold"
        out_dir.mkdir(parents=True, exist_ok=True)
        parq = out_dir / "per_prediction.parquet"
        new_parqs.append(parq)
        if parq.exists():
            print(f"\n[SKIP] {name} cached")
            quick_metrics(pd.read_parquet(parq), name)
            continue
        print(f"\n=== Training {name} ===")
        t0 = time.time()
        per_pred = train_one_model(
            lambda nf, na: cls(nf, na),
            name, splits, features_18, asset_codes, per_asset, device,
        )
        print(f"  done in {(time.time()-t0)/60:.1f} min")
        per_pred.to_parquet(parq, index=False)
        quick_metrics(per_pred, name)

    # 2. Build 6-way ensembles
    parqs_6 = [p for _, p in EXISTING] + new_parqs
    print(f"\n[INFO] 6 models: {[m for m, _ in EXISTING + new_models]}")
    merged = merge_n(parqs_6)
    n_models = 6

    out_dir = OUT_BASE / "diverse_6way"
    out_dir.mkdir(parents=True, exist_ok=True)

    schemes = []

    # Equal 1/6
    print("\n--- Building 6-way equal ensemble ---")
    eq = build_weighted(merged, [1/6] * 6, "Ens_6way_equal", n_models)
    eq_parq = out_dir / "equal_per_prediction.parquet"
    eq.to_parquet(eq_parq, index=False)
    quick_metrics(eq, "6-way equal")
    schemes.append(("6way_equal", eq_parq))

    # Ridge per-asset alpha=1
    print("\n--- Building 6-way Ridge per-asset (a=1) ---")
    r1, rw1 = ridge_per_asset(merged, 1.0, n_models, "Ens_6way_ridge_pa1")
    r1_parq = out_dir / "ridge_per_asset_a1_per_prediction.parquet"
    r1.to_parquet(r1_parq, index=False)
    pd.DataFrame(rw1).to_csv(out_dir / "ridge_per_asset_a1_weights.csv", index=False)
    quick_metrics(r1, "6-way ridge per_asset a1")
    schemes.append(("6way_ridge_per_asset_a1", r1_parq))

    # Ridge per-asset alpha=5
    print("\n--- Building 6-way Ridge per-asset (a=5) ---")
    r5, rw5 = ridge_per_asset(merged, 5.0, n_models, "Ens_6way_ridge_pa5")
    r5_parq = out_dir / "ridge_per_asset_a5_per_prediction.parquet"
    r5.to_parquet(r5_parq, index=False)
    pd.DataFrame(rw5).to_csv(out_dir / "ridge_per_asset_a5_weights.csv", index=False)
    quick_metrics(r5, "6-way ridge per_asset a5")
    schemes.append(("6way_ridge_per_asset_a5", r5_parq))

    # Ridge global alpha=1
    print("\n--- Building 6-way Ridge global (a=1) ---")
    rg, rgw = ridge_global(merged, 1.0, n_models, "Ens_6way_ridge_g1")
    rg_parq = out_dir / "ridge_global_a1_per_prediction.parquet"
    rg.to_parquet(rg_parq, index=False)
    pd.DataFrame(rgw).to_csv(out_dir / "ridge_global_a1_weights.csv", index=False)
    print(f"  global Ridge weights per fold:")
    wdf = pd.DataFrame(rgw)
    print(wdf.round(4).to_string(index=False))
    quick_metrics(rg, "6-way ridge global a1")
    schemes.append(("6way_ridge_global_a1", rg_parq))

    # 3. BL backtests
    summaries = []
    for sc, parq in schemes:
        print(f"\n[INFO] BL backtest: {sc}")
        agg = run_bl(per_pred_path=parq, output_dir=out_dir, run_name=sc,
                      horizon_days=5, rebalance_every_n_days=5, splits_override=splits)
        agg["scheme"] = sc
        summaries.append(agg)

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(out_dir / "diverse_6way_compare.csv", index=False)

    print("\n" + "=" * 100)
    print("=== 6-way diverse DL ensemble — BL leaderboard ===")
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
