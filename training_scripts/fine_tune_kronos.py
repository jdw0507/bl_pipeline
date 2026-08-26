"""
kronos/finetune_us/fine_tune_kronos.py
=======================================
Fine-tune Kronos-small on the 22 US-equity OHLCV panel, restricted to
dates strictly before fold 0's view_start (2023-04-24).  This guarantees
zero look-ahead leakage for every fold of the 5-fold expanding setup.

Design
------
* Pooled across assets: each (asset, window_start_idx) is one training sample.
* Window = lookback (400) + predict (5) + 1 = 406 tokens (per Kronos training
  recipe: the model predicts next-token over the full sequence).
* Tokenizer is frozen (KronosTokenizer); only the base Kronos predictor is
  trained.
* Time stamps (minute / hour / weekday / day / month) computed per window.
* Train / val split: 90 / 10 of the window pool (random by seed).
* Optimizer: AdamW + OneCycleLR, max_lr = 1e-6 (template default).
* Loss: dual-head cross-entropy (model.head.compute_loss).

Run
---
    python kronos/finetune_us/fine_tune_kronos.py

Output
------
    kronos/finetune_us/finetuned/Kronos-small-us-daily/best_model/...
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

THIS = Path(__file__).resolve().parent
ROOT = THIS.parent.parent
sys.path.insert(0, str(ROOT / "kronos" / "Kronos_repo"))

from model import Kronos, KronosTokenizer

# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
OHLC_PARQUET   = ROOT / "kronos" / "data" / "ohlc_all.parquet"
PRETRAINED_TOK = "NeoQuasar/Kronos-Tokenizer-base"
PRETRAINED_MOD = "NeoQuasar/Kronos-small"
SAVE_DIR       = THIS / "finetuned" / "Kronos-small-us-daily"

CUTOFF_DATE    = pd.Timestamp("2023-04-24")  # fold 0 view_start

LOOKBACK       = 400
PREDICT        = 5
WINDOW         = LOOKBACK + PREDICT + 1     # 406 (we shift by 1 inside the loop)

BATCH_SIZE     = 64
EPOCHS         = 8
LR             = 1.0e-6
WEIGHT_DECAY   = 0.1
ADAM_BETAS     = (0.9, 0.95)
GRAD_CLIP      = 3.0

CLIP           = 5.0
TRAIN_RATIO    = 0.9
SEED           = 42

NUM_WORKERS    = 0  # Windows + small dataset; in-process is fine


# --------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------
class PooledOHLCDataset(Dataset):
    """One training sample = a (asset, start_idx) window of length WINDOW."""

    feature_list = ["open", "high", "low", "close", "volume", "amount"]
    time_feature_list = ["minute", "hour", "weekday", "day", "month"]

    def __init__(self, ohlc_df: pd.DataFrame, window: int, clip: float = 5.0):
        self.window = window
        self.clip = clip

        per_asset = []
        sample_keys = []  # list of (asset_idx_in_arrays, local_start_idx)

        for asset, g in ohlc_df.groupby("symbol", sort=True):
            g = g.sort_values("timestamps").reset_index(drop=True)
            if len(g) < window:
                continue
            # amount = volume * mean(open, high, low, close)  (KronosPredictor default)
            mean_price = g[["open", "high", "low", "close"]].mean(axis=1)
            g = g.assign(amount=g["volume"].astype(np.float64) * mean_price.astype(np.float64))

            ts = pd.to_datetime(g["timestamps"])
            time_df = pd.DataFrame({
                "minute":  ts.dt.minute,
                "hour":    ts.dt.hour,
                "weekday": ts.dt.weekday,
                "day":     ts.dt.day,
                "month":   ts.dt.month,
            })

            feats = g[self.feature_list].astype(np.float32).values
            tfeats = time_df[self.time_feature_list].astype(np.float32).values

            asset_idx = len(per_asset)
            per_asset.append((asset, feats, tfeats))

            n = len(g)
            n_windows = n - window + 1
            for s in range(n_windows):
                sample_keys.append((asset_idx, s))

        self.per_asset = per_asset
        self.sample_keys = sample_keys

    def __len__(self):
        return len(self.sample_keys)

    def asset_summary(self):
        return [(a, feats.shape[0]) for a, feats, _ in self.per_asset]

    def __getitem__(self, idx: int):
        asset_idx, start = self.sample_keys[idx]
        _, feats, tfeats = self.per_asset[asset_idx]
        end = start + self.window

        x = feats[start:end].astype(np.float32).copy()
        x_stamp = tfeats[start:end].astype(np.float32).copy()

        x_mean = x.mean(axis=0)
        x_std = x.std(axis=0)
        x = (x - x_mean) / (x_std + 1e-5)
        x = np.clip(x, -self.clip, self.clip)

        return torch.from_numpy(x), torch.from_numpy(x_stamp)


# --------------------------------------------------------------------------
# train / val loop
# --------------------------------------------------------------------------
def split_train_val(n_total: int, train_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_total)
    rng.shuffle(idx)
    n_train = int(n_total * train_ratio)
    return idx[:n_train].tolist(), idx[n_train:].tolist()


class SubsetView(Dataset):
    def __init__(self, base: Dataset, indices):
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[self.indices[i]]


def evaluate(model, tokenizer, loader, device) -> float:
    model.eval()
    total, n_batches = 0.0, 0
    with torch.no_grad():
        for x, x_stamp in loader:
            x = x.to(device, non_blocking=True)
            x_stamp = x_stamp.to(device, non_blocking=True)
            tok0, tok1 = tokenizer.encode(x, half=True)
            tok_in = (tok0[:, :-1], tok1[:, :-1])
            tok_out = (tok0[:, 1:], tok1[:, 1:])
            logits = model(tok_in[0], tok_in[1], x_stamp[:, :-1, :])
            loss, _, _ = model.head.compute_loss(logits[0], logits[1], tok_out[0], tok_out[1])
            total += loss.item()
            n_batches += 1
    return total / max(1, n_batches)


def main():
    t0 = time.time()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device}  cuda_dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # ----- data -----
    print(f"[INFO] loading {OHLC_PARQUET}")
    ohlc = pd.read_parquet(OHLC_PARQUET)
    ohlc["timestamps"] = pd.to_datetime(ohlc["timestamps"])
    n_before = len(ohlc)
    ohlc = ohlc[ohlc["timestamps"] < CUTOFF_DATE].copy()
    print(f"[INFO] kept {len(ohlc):,}/{n_before:,} rows (< {CUTOFF_DATE.date()})")

    dataset = PooledOHLCDataset(ohlc, window=WINDOW, clip=CLIP)
    print(f"[INFO] asset windows  (each asset: rows)")
    for a, n in dataset.asset_summary():
        print(f"   {a:>5}  rows={n:>5}")
    print(f"[INFO] total samples = {len(dataset):,}")

    train_idx, val_idx = split_train_val(len(dataset), TRAIN_RATIO, SEED)
    print(f"[INFO] train={len(train_idx):,}  val={len(val_idx):,}")

    train_ds = SubsetView(dataset, train_idx)
    val_ds   = SubsetView(dataset, val_idx)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)

    # ----- model -----
    print("[INFO] loading pretrained Kronos-Tokenizer-base + Kronos-small")
    tokenizer = KronosTokenizer.from_pretrained(PRETRAINED_TOK).to(device).eval()
    for p in tokenizer.parameters():
        p.requires_grad = False

    model = Kronos.from_pretrained(PRETRAINED_MOD).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] model params = {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR, betas=ADAM_BETAS, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR,
        steps_per_epoch=max(1, len(train_loader)),
        epochs=EPOCHS, pct_start=0.05, div_factor=10,
    )

    print(f"[INFO] starting training  epochs={EPOCHS}  batch={BATCH_SIZE}  lr={LR:g}")
    print(f"[INFO] steps/epoch={len(train_loader)}  val batches={len(val_loader)}")

    best_val = float("inf")
    history = []

    for epoch in range(EPOCHS):
        ep_t = time.time()
        model.train()
        running, n_batches = 0.0, 0
        for batch_idx, (x, x_stamp) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            x_stamp = x_stamp.to(device, non_blocking=True)

            with torch.no_grad():
                tok0, tok1 = tokenizer.encode(x, half=True)
            tok_in0  = tok0[:, :-1]; tok_in1  = tok1[:, :-1]
            tok_out0 = tok0[:, 1:];  tok_out1 = tok1[:, 1:]
            stamp_in = x_stamp[:, :-1, :]

            logits = model(tok_in0, tok_in1, stamp_in)
            loss, s1_loss, s2_loss = model.head.compute_loss(
                logits[0], logits[1], tok_out0, tok_out1,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            running += loss.item()
            n_batches += 1
            if (batch_idx + 1) % 50 == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                print(f"  ep {epoch+1} step {batch_idx+1}/{len(train_loader)}  "
                      f"loss={loss.item():.4f}  s1={s1_loss.item():.4f}  s2={s2_loss.item():.4f}  lr={lr_now:.2e}")

        avg_train = running / max(1, n_batches)
        avg_val   = evaluate(model, tokenizer, val_loader, device)
        dt = (time.time() - ep_t) / 60.0
        print(f"[EP {epoch+1}/{EPOCHS}]  train={avg_train:.4f}  val={avg_val:.4f}  dt={dt:.1f} min")
        history.append({"epoch": epoch+1, "train_loss": avg_train, "val_loss": avg_val, "minutes": dt})

        if avg_val < best_val:
            best_val = avg_val
            best_dir = SAVE_DIR / "best_model"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            print(f"  [SAVE] new best  val={best_val:.4f}  -> {best_dir}")

    # final
    last_dir = SAVE_DIR / "last_model"
    last_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(last_dir)
    print(f"[INFO] last model saved -> {last_dir}")

    with open(SAVE_DIR / "training_history.json", "w") as f:
        json.dump({
            "config": {
                "cutoff_date": str(CUTOFF_DATE.date()),
                "lookback": LOOKBACK, "predict": PREDICT,
                "batch_size": BATCH_SIZE, "epochs": EPOCHS,
                "lr": LR, "weight_decay": WEIGHT_DECAY,
                "seed": SEED, "train_ratio": TRAIN_RATIO,
                "n_assets": len(dataset.per_asset),
                "n_train_samples": len(train_idx),
                "n_val_samples": len(val_idx),
                "n_params": n_params,
            },
            "history": history,
            "best_val_loss": best_val,
        }, f, indent=2)

    print(f"\n[INFO] DONE.  best val loss = {best_val:.4f}")
    print(f"[INFO] total wall time = {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
