"""Optuna HPO for sequence DL (LSTM / Transformer) on fold 0 only.

Each trial trains the architecture on fold 0's model_train with last 15% as
internal time-ordered validation, scored by val MSE. Best hyperparameters are
saved to JSON and applied to all folds.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dl_arch import get_arch_factory
from .dl_pooled import (
    _build_per_asset, _collect_samples, _to_tensors,
    _eval_batched, STREAMING_THRESHOLD,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _train_eval_dl_once(
    arch: str, arch_kwargs: dict, n_features: int, n_assets: int,
    X_tr, A_tr, Y_tr, X_va, A_va, Y_va,
    train_cfg: dict, device,
):
    """One training run; returns (best_val_mse). Streaming-aware."""
    torch.manual_seed(train_cfg.get("seed", 42)); np.random.seed(train_cfg.get("seed", 42))
    arch_cls = get_arch_factory(arch)
    model = arch_cls(n_features, n_assets, lookback=train_cfg["lookback"], **arch_kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                             weight_decay=train_cfg.get("weight_decay", 1e-5))
    loss_fn = nn.MSELoss()
    # Detect streaming mode from where the input tensors live
    streaming = (hasattr(X_tr, "device") and X_tr.device.type == "cpu" and device != "cpu")
    loader = DataLoader(TensorDataset(X_tr, A_tr, Y_tr),
                         batch_size=train_cfg["batch_size"], shuffle=True,
                         pin_memory=streaming, num_workers=0)
    best_val = float("inf"); no_imp = 0
    for epoch in range(train_cfg["max_epochs"]):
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
        v = _eval_batched(model, X_va, A_va, Y_va, loss_fn, device)
        if v < best_val - 1e-7:
            best_val = v; no_imp = 0
        else:
            no_imp += 1
            if no_imp >= train_cfg["patience"]: break
    del model, opt
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return best_val


def hpo_dl_on_fold0(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    features: list,
    arch: str,                       # "lstm" / "transformer"
    n_trials: int,
    lookback: int = 30,
    batch_size: int = 256,
    max_epochs: int = 60,
    patience: int = 8,
    seed: int = 42,
    target_col: str = "target_5d",
    device: str | None = None,
) -> dict:
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    panel = panel.copy()
    panel[features] = panel[features].fillna(0.0)
    assets = sorted(panel["asset"].unique().tolist())
    asset_codes = {a: i for i, a in enumerate(assets)}
    per_asset = _build_per_asset(panel, features, target_col)
    n_features = len(features); n_assets = len(asset_codes)

    fold0 = splits.iloc[0]
    samples = _collect_samples(per_asset, asset_codes,
                                 fold0.model_train_start, fold0.model_train_end, lookback)
    samples = sorted(samples, key=lambda s: s[4])
    n_val = max(int(0.15 * len(samples)), 100)
    samp_tr = samples[:-n_val]
    samp_va = samples[-n_val:]
    # streaming mode (CPU storage) when training set is large
    streaming = len(samp_tr) >= STREAMING_THRESHOLD and device != "cpu"
    X_tr, A_tr, Y_tr, _, _, stats = _to_tensors(samp_tr, device, fit_stats=None, keep_on_cpu=streaming)
    X_va, A_va, Y_va, _, _, _     = _to_tensors(samp_va, device, fit_stats=stats, keep_on_cpu=streaming)
    print(f"[hpo {arch}] fold 0  tr={len(samp_tr)}  va={len(samp_va)}  trials={n_trials}  "
          f"streaming={streaming}")

    def objective(trial):
        d_model = trial.suggest_categorical("d_model", [64, 128, 256])
        n_layers = trial.suggest_categorical("n_layers", [1, 2, 3, 4]) if arch == "lstm" \
                   else trial.suggest_categorical("n_layers", [2, 4, 6])
        dropout = trial.suggest_float("dropout", 0.05, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
        arch_kwargs = {"d_model": d_model, "n_layers": n_layers, "dropout": dropout}
        if arch == "transformer":
            n_heads = trial.suggest_categorical("n_heads", [4, 8])
            if d_model % n_heads != 0:
                # require d_model divisible by n_heads — penalise infeasible
                raise optuna.TrialPruned()
            arch_kwargs["n_heads"] = n_heads
        train_cfg = {
            "lookback": lookback, "batch_size": batch_size,
            "max_epochs": max_epochs, "patience": patience,
            "lr": lr, "weight_decay": 1e-5, "seed": seed,
        }
        try:
            v = _train_eval_dl_once(arch, arch_kwargs, n_features, n_assets,
                                     X_tr, A_tr, Y_tr, X_va, A_va, Y_va, train_cfg, device)
            return v
        except RuntimeError as e:
            # OOM or shape issue
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            raise optuna.TrialPruned()

    study = optuna.create_study(direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    print(f"[hpo {arch}] best val MSE = {study.best_value:.6e}")
    print(f"[hpo {arch}] best params: {best}")
    return best
