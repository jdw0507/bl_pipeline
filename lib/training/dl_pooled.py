"""Unified pooled walk-forward DL trainer.

Trains the given architecture on each fold's model_train period (with internal
15% time-ordered validation for early stopping), then predicts on view_build +
test. Returns a per-prediction DataFrame matching the schema bl_modeling.py
consumes.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dl_arch import get_arch_factory
from .calibration import add_per_prediction_metrics


def _build_per_asset(panel: pd.DataFrame, features: list, target_col: str):
    """Per-asset preprocessing: NaN -> 0, sort by date, store X / dates / y arrays."""
    per_asset = {}
    for asset, g in panel.groupby("asset"):
        g = g.sort_values("date").reset_index(drop=True)
        X = g[features].values.astype(np.float32)
        X = np.where(np.isnan(X), 0.0, X)
        per_asset[asset] = {
            "X": X,
            "dates": g["date"].values,
            "y": g[target_col].values.astype(np.float32),
            "n": len(g),
        }
    return per_asset


def _collect_samples(per_asset, asset_codes, d0, d1, lookback):
    samples = []
    for asset, data in per_asset.items():
        a_id = asset_codes[asset]
        dates = pd.to_datetime(data["dates"])
        mask = (dates >= pd.Timestamp(d0)) & (dates <= pd.Timestamp(d1))
        valid_idx = np.where(mask)[0]
        for i in valid_idx:
            if i < lookback - 1: continue
            tgt = data["y"][i]
            if np.isnan(tgt): continue
            samples.append((data["X"][i - lookback + 1: i + 1], a_id, tgt, asset, dates[i]))
    return samples


def _to_tensors(samples, device, fit_stats=None, keep_on_cpu: bool = False):
    """Build (X, A, Y) tensors from samples.

    If `keep_on_cpu=True`, the returned tensors stay on CPU (the caller is
    responsible for transferring batches to GPU as needed). This is required
    for large training sets (≥500K samples) to avoid GPU OOM — letting the
    DataLoader move batches with pin_memory + non_blocking is far cheaper
    than allocating ~1.5GB on the device up front.

    Default behaviour (keep_on_cpu=False) preserves the legacy 22-asset code
    path that loads everything to GPU once.
    """
    if not samples:
        return None, None, None, None, None, fit_stats
    seqs = np.stack([s[0] for s in samples])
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
    target_device = "cpu" if keep_on_cpu else device
    x = torch.tensor(seqs_norm, dtype=torch.float32, device=target_device)
    a = torch.tensor(aids,      dtype=torch.long,    device=target_device)
    y = torch.tensor(tgts,      dtype=torch.float32, device=target_device)
    return x, a, y, metas_a, metas_d, fit_stats


# Threshold (in samples) beyond which we switch to streaming-from-CPU mode.
# Empirically, ~500K samples × lookback 30 × 13 features × 4 bytes ≈ 0.8 GB,
# which is the largest tensor that comfortably fits on a 24GB GPU alongside
# model + gradients + activations for a Transformer with d_model=256, 4 layers.
STREAMING_THRESHOLD = 400_000


def _eval_batched(model, X, A, Y, loss_fn, device, batch_size: int = 2048):
    """Compute validation loss in batches (X/A/Y may be on CPU)."""
    model.eval()
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = X[i:i+batch_size].to(device, non_blocking=True)
            ab = A[i:i+batch_size].to(device, non_blocking=True)
            yb = Y[i:i+batch_size].to(device, non_blocking=True)
            v = loss_fn(model(xb, ab), yb).item()
            total_loss += v * len(xb); total_n += len(xb)
    return total_loss / max(total_n, 1)


def train_dl_pooled(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    features: list,
    arch: str,
    arch_kwargs: dict,         # e.g. {"d_model": 128, "n_heads": 8, "n_layers": 4, "dropout": 0.25}
    train_cfg: dict,            # {"lookback": 30, "batch_size": 256, "max_epochs": 80, "patience": 12, "lr": 3e-4, "weight_decay": 1e-5, "seed": 42}
    model_name: str,
    target_col: str = "target_5d",
    device: str | None = None,
) -> pd.DataFrame:
    """Pooled walk-forward DL training.  Returns per-prediction long DataFrame."""
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    lookback     = train_cfg.get("lookback", 30)
    batch_size   = train_cfg.get("batch_size", 256)
    max_epochs   = train_cfg.get("max_epochs", 80)
    patience     = train_cfg.get("patience", 12)
    lr           = train_cfg.get("lr", 3e-4)
    weight_decay = train_cfg.get("weight_decay", 1e-5)
    seed         = train_cfg.get("seed", 42)

    # Stable asset code mapping
    assets = sorted(panel["asset"].unique().tolist())
    asset_codes = {a: i for i, a in enumerate(assets)}

    per_asset = _build_per_asset(panel, features, target_col)
    n_features = len(features); n_assets = len(asset_codes)
    arch_cls = get_arch_factory(arch)

    all_rows = []
    for sr in splits.itertuples(index=False):
        fold_row = sr._asdict()
        fold_id = int(fold_row["fold_id"])
        t0 = time.time()

        train_samples = _collect_samples(per_asset, asset_codes,
                                           fold_row["model_train_start"], fold_row["model_train_end"], lookback)
        train_samples = sorted(train_samples, key=lambda s: s[4])
        if len(train_samples) < 200:
            print(f"  [fold {fold_id}] too few training samples ({len(train_samples)}); skipping")
            continue
        n_val = max(int(0.15 * len(train_samples)), 100)
        samp_tr = train_samples[:-n_val]
        samp_va = train_samples[-n_val:]

        # streaming mode for large universes (SP500) to avoid GPU OOM
        streaming = len(samp_tr) >= STREAMING_THRESHOLD and device != "cpu"
        X_tr, A_tr, Y_tr, _, _, stats = _to_tensors(samp_tr, device, fit_stats=None, keep_on_cpu=streaming)
        X_va, A_va, Y_va, _, _, _     = _to_tensors(samp_va, device, fit_stats=stats, keep_on_cpu=streaming)

        torch.manual_seed(seed); np.random.seed(seed)
        model = arch_cls(n_features, n_assets, lookback=lookback, **arch_kwargs).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()

        ds = TensorDataset(X_tr, A_tr, Y_tr)
        # pin_memory only helps when source is CPU
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                             pin_memory=streaming, num_workers=0)

        best_val = float("inf"); best_state = None; no_imp = 0
        for epoch in range(max_epochs):
            model.train()
            for xb, ab, yb in loader:
                if streaming:
                    xb = xb.to(device, non_blocking=True)
                    ab = ab.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                opt.zero_grad()
                loss = loss_fn(model(xb, ab), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            # batched validation works whether tensors are on CPU or GPU
            v_loss = _eval_batched(model, X_va, A_va, Y_va, loss_fn, device)
            if v_loss < best_val - 1e-7:
                best_val = v_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience: break
        if best_state is not None:
            model.load_state_dict(best_state)

        # predict each split (always batched; X may be on CPU when streaming)
        for split_name, attr_start, attr_end in [
            ("view_build", fold_row["view_start"], fold_row["view_end"]),
            ("test",       fold_row["test_start"], fold_row["test_end"]),
        ]:
            samples = _collect_samples(per_asset, asset_codes, attr_start, attr_end, lookback)
            if not samples: continue
            X, A, Y, asset_strs, dates, _ = _to_tensors(samples, device, fit_stats=stats,
                                                          keep_on_cpu=streaming)
            model.eval()
            preds = []
            with torch.no_grad():
                bs = 1024
                for i in range(0, len(X), bs):
                    xb = X[i:i+bs]; ab = A[i:i+bs]
                    if streaming:
                        xb = xb.to(device, non_blocking=True)
                        ab = ab.to(device, non_blocking=True)
                    preds.append(model(xb, ab).cpu().numpy())
            y_pred = np.concatenate(preds)
            y_arr = Y.cpu().numpy() if hasattr(Y, "cpu") else np.asarray(Y)
            for asset, date, yp, yt in zip(asset_strs, dates, y_pred, y_arr):
                all_rows.append({
                    "date": pd.Timestamp(date), "asset": asset,
                    "y_pred": float(yp), "y_true": float(yt),
                    "fold_id": fold_id, "evaluation_split": split_name,
                    "model": model_name,
                })

        # free GPU
        del model, opt
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(f"  [fold {fold_id}] params={n_params:,}  best_val={best_val:.4e}  dt={time.time()-t0:.1f}s")

    return add_per_prediction_metrics(pd.DataFrame(all_rows))
