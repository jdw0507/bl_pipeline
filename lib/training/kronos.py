"""Kronos foundation-model training and inference.

Requires the external Kronos repo (https://github.com/NeoQuasar/Kronos) on the
Python path; configure via cfg.predict.kronos.repo_path (defaults to None ->
expects model.* importable). Without it, all Kronos models are skipped with a
clear warning.

Produces 4 model variants:
  Kronos_zeroshot_raw  : NeoQuasar/Kronos-small zero-shot, HPO-tuned inference params
  Kronos_zeroshot_cal  : zero-shot + Ridge per (fold, asset) calibration on view_build
  Kronos_finetuned_raw : fine-tuned on US daily (pre-cutoff), HPO inference
  Kronos_finetuned_cal : fine-tuned + Ridge calibration

Fine-tuning runs once across all assets pooled, with cutoff strictly before
fold 0's view_start to avoid leakage on every fold.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .calibration import add_per_prediction_metrics, ridge_calibrate_per_fold_asset


def _try_import_kronos(repo_path: str | None):
    """Try to import the Kronos model classes; return (Kronos, KronosTokenizer, KronosPredictor)
    or raise ImportError."""
    if repo_path:
        rp = Path(repo_path).resolve()
        if rp.exists():
            sys.path.insert(0, str(rp))
    from model import Kronos, KronosTokenizer, KronosPredictor   # noqa: E402
    return Kronos, KronosTokenizer, KronosPredictor


def _build_asset_lookups(ohlc_df: pd.DataFrame) -> dict:
    out = {}
    for sym, g in ohlc_df.groupby("symbol"):
        g = g.sort_values("timestamps").reset_index(drop=True)
        g["date_only"] = g["timestamps"].dt.normalize()
        out[sym] = g
    return out


def _collect_unique_inputs(splits: pd.DataFrame, actual_dates_by_fold: dict,
                             asset_lookups: dict, lookback: int, horizon_days: int):
    """For each (asset, date) needed in any fold's view_build+test, build the
    (lookback, OHLC) input + future timestamp series."""
    pair_to_index, inputs = {}, []
    for fid, dates_by_split in actual_dates_by_fold.items():
        for split_name, asset_dates in dates_by_split.items():
            for (asset, date) in asset_dates:
                key = (asset, pd.Timestamp(date).normalize())
                if key in pair_to_index: continue
                if asset not in asset_lookups: continue
                g = asset_lookups[asset]
                idxs = np.where(g["date_only"].values <= date)[0]
                if len(idxs) == 0 or idxs[-1] + 1 < lookback: continue
                end_pos = idxs[-1] + 1
                start_pos = end_pos - lookback
                if start_pos < 0: continue
                window = g.iloc[start_pos:end_pos]
                x_df = window[["open", "high", "low", "close"]].reset_index(drop=True)
                x_ts = window["timestamps"].reset_index(drop=True)
                last_ts = x_ts.iloc[-1]
                y_ts = pd.Series(pd.bdate_range(start=last_ts + pd.Timedelta(days=1),
                                                 periods=horizon_days))
                pair_to_index[key] = len(inputs)
                inputs.append((asset, date, x_df, x_ts, y_ts, float(window["close"].iloc[-1])))
    return inputs, pair_to_index


def _batched_predict(predictor, inputs, batch_size, pred_len, T, top_p, sample_count):
    out = []
    n = len(inputs)
    t0 = time.time()
    for i in range(0, n, batch_size):
        chunk = inputs[i:i+batch_size]
        preds = predictor.predict_batch(
            df_list=[c[2] for c in chunk],
            x_timestamp_list=[c[3] for c in chunk],
            y_timestamp_list=[c[4] for c in chunk],
            pred_len=pred_len, T=T, top_p=top_p, sample_count=sample_count, verbose=False,
        )
        out.extend(preds)
        done = i + len(chunk)
        if done % (batch_size * 10) == 0 or done == n:
            dt = (time.time() - t0) / 60.0
            eta = dt / done * (n - done) if done > 0 else 0
            print(f"  predicted {done}/{n} ({dt:.1f} min, ETA {eta:.1f} min)")
    return out


def kronos_predict(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    ohlc_path: Path,
    kronos_cfg: dict,
    model_name: str,
    kronos_repo_path: str | None,
    pretrained_predictor_path: str = "NeoQuasar/Kronos-small",
    pretrained_tokenizer_path: str = "NeoQuasar/Kronos-Tokenizer-base",
    target_col: str = "target_5d",
) -> pd.DataFrame:
    """Run Kronos inference on each unique (asset, date) in the view_build + test
    portions of all 5 folds. Returns RAW (uncalibrated) per-prediction DataFrame."""
    import torch
    try:
        Kronos, KronosTokenizer, _ = _try_import_kronos(kronos_repo_path)
    except ImportError as e:
        raise SystemExit(f"[kronos] cannot import Kronos repo. set predict.kronos.repo_path or install. ({e})")
    # KronosPredictor is also there
    from model import KronosPredictor    # noqa: E402

    sample_count = kronos_cfg["sample_count"]
    T            = kronos_cfg["T"]
    top_p        = kronos_cfg["top_p"]
    lookback     = kronos_cfg["lookback"]
    horizon_days = kronos_cfg.get("horizon_days", 5)
    batch_size   = kronos_cfg.get("batch_size", 64)
    max_context  = kronos_cfg.get("max_context", 512)

    ohlc = pd.read_parquet(ohlc_path)
    ohlc["timestamps"] = pd.to_datetime(ohlc["timestamps"])
    asset_lookups = _build_asset_lookups(ohlc)

    # Collect (asset, date) pairs per fold/split from panel
    actual_dates = {}
    for sr in splits.itertuples(index=False):
        fid = int(sr.fold_id)
        actual_dates[fid] = {}
        for split_name, d0, d1 in [
            ("view_build", sr.view_start, sr.view_end),
            ("test",       sr.test_start, sr.test_end),
        ]:
            sub = panel[(panel["date"] >= pd.Timestamp(d0)) & (panel["date"] <= pd.Timestamp(d1))]
            actual_dates[fid][split_name] = list(zip(sub["asset"].values,
                                                       pd.to_datetime(sub["date"]).values))

    print(f"[kronos] collecting inputs ...")
    inputs, _ = _collect_unique_inputs(splits, actual_dates, asset_lookups,
                                          lookback, horizon_days)
    print(f"[kronos]   unique inputs: {len(inputs)}")

    print(f"[kronos] loading models  predictor={pretrained_predictor_path}  tokenizer={pretrained_tokenizer_path}")
    tokenizer = KronosTokenizer.from_pretrained(pretrained_tokenizer_path)
    model = Kronos.from_pretrained(pretrained_predictor_path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=max_context)
    print(f"[kronos]   device={device}  sample_count={sample_count}  T={T:.3f}  top_p={top_p:.3f}  lookback={lookback}")

    torch.manual_seed(42)
    pred_dfs = _batched_predict(predictor, inputs, batch_size, horizon_days, T, top_p, sample_count)

    pred_lookup = {}
    for (asset, date, _, _, _, last_close), pdf in zip(inputs, pred_dfs):
        if pdf is None or len(pdf) < horizon_days: continue
        pred_close = float(pdf["close"].iloc[horizon_days - 1])
        if not np.isfinite(pred_close) or last_close <= 0: continue
        pred_lookup[(asset, pd.Timestamp(date).normalize())] = (pred_close / last_close) - 1.0

    rows = []
    for sr in splits.itertuples(index=False):
        fid = int(sr.fold_id)
        for split_name, d0, d1 in [
            ("view_build", sr.view_start, sr.view_end),
            ("test",       sr.test_start, sr.test_end),
        ]:
            sub = panel[(panel["date"] >= pd.Timestamp(d0)) & (panel["date"] <= pd.Timestamp(d1))]
            for _, r in sub.iterrows():
                key = (r["asset"], pd.Timestamp(r["date"]).normalize())
                rows.append({
                    "date": r["date"], "asset": r["asset"],
                    "y_pred": pred_lookup.get(key, np.nan),
                    "y_true": float(r[target_col]) if pd.notna(r[target_col]) else np.nan,
                    "fold_id": fid, "evaluation_split": split_name,
                    "model": model_name,
                })
    return add_per_prediction_metrics(pd.DataFrame(rows))


# --------------------------------------------------------------------------
# Fine-tuning
# --------------------------------------------------------------------------
def fine_tune_kronos(
    ohlc_path: Path,
    output_dir: Path,
    cutoff_date: pd.Timestamp,
    kronos_cfg: dict,
    kronos_repo_path: str | None,
    pretrained_predictor_path: str = "NeoQuasar/Kronos-small",
    pretrained_tokenizer_path: str = "NeoQuasar/Kronos-Tokenizer-base",
) -> Path:
    """Pooled fine-tuning of Kronos on US daily OHLC, cutoff_date strict
    (training data only before cutoff_date). Returns path to best checkpoint."""
    import torch
    from torch.utils.data import Dataset, DataLoader

    try:
        Kronos, KronosTokenizer, _ = _try_import_kronos(kronos_repo_path)
    except ImportError as e:
        raise SystemExit(f"[kronos] cannot import Kronos repo. set predict.kronos.repo_path or install. ({e})")

    save_dir = output_dir / "Kronos-small-us-daily"
    save_dir.mkdir(parents=True, exist_ok=True)

    lookback   = kronos_cfg.get("ft_lookback", 400)
    predict_w  = kronos_cfg.get("ft_predict_window", 5)
    clip       = kronos_cfg.get("ft_clip", 5.0)
    batch_size = kronos_cfg.get("ft_batch_size", 64)
    epochs     = kronos_cfg.get("ft_epochs", 8)
    lr         = kronos_cfg.get("ft_lr", 1e-6)
    wd         = kronos_cfg.get("ft_weight_decay", 0.1)
    train_ratio = kronos_cfg.get("ft_train_ratio", 0.9)
    seed       = kronos_cfg.get("ft_seed", 42)
    window     = lookback + predict_w + 1

    # Build dataset
    class PooledOHLCDataset(Dataset):
        feature_list = ["open", "high", "low", "close", "volume", "amount"]
        time_feature_list = ["minute", "hour", "weekday", "day", "month"]
        def __init__(self, ohlc_df, window, clip):
            self.window = window; self.clip = clip
            per_asset, sample_keys = [], []
            for asset, g in ohlc_df.groupby("symbol", sort=True):
                g = g.sort_values("timestamps").reset_index(drop=True)
                if len(g) < window: continue
                mp = g[["open","high","low","close"]].mean(axis=1)
                g = g.assign(amount=g["volume"].astype(np.float64) * mp.astype(np.float64))
                ts = pd.to_datetime(g["timestamps"])
                tdf = pd.DataFrame({
                    "minute": ts.dt.minute, "hour": ts.dt.hour, "weekday": ts.dt.weekday,
                    "day":    ts.dt.day,    "month": ts.dt.month,
                })
                feats  = g[self.feature_list].astype(np.float32).values
                tfeats = tdf[self.time_feature_list].astype(np.float32).values
                ai = len(per_asset)
                per_asset.append((asset, feats, tfeats))
                for s in range(len(g) - window + 1):
                    sample_keys.append((ai, s))
            self.per_asset, self.sample_keys = per_asset, sample_keys
        def __len__(self): return len(self.sample_keys)
        def __getitem__(self, idx):
            ai, s = self.sample_keys[idx]
            _, feats, tfeats = self.per_asset[ai]
            x = feats[s:s+self.window].astype(np.float32).copy()
            t = tfeats[s:s+self.window].astype(np.float32).copy()
            mu = x.mean(axis=0); sd = x.std(axis=0)
            x = (x - mu) / (sd + 1e-5)
            x = np.clip(x, -self.clip, self.clip)
            return torch.from_numpy(x), torch.from_numpy(t)

    ohlc = pd.read_parquet(ohlc_path)
    ohlc["timestamps"] = pd.to_datetime(ohlc["timestamps"])
    n_before = len(ohlc)
    ohlc = ohlc[ohlc["timestamps"] < cutoff_date].copy()
    print(f"[kronos.ft] kept {len(ohlc):,}/{n_before:,} rows  (< {cutoff_date.date()})")

    dataset = PooledOHLCDataset(ohlc, window=window, clip=clip)
    print(f"[kronos.ft]   total samples: {len(dataset):,}")
    rng = np.random.default_rng(seed)
    idx = np.arange(len(dataset)); rng.shuffle(idx)
    n_tr = int(len(dataset) * train_ratio)
    tr_idx, va_idx = idx[:n_tr].tolist(), idx[n_tr:].tolist()
    print(f"[kronos.ft]   train: {len(tr_idx):,}  val: {len(va_idx):,}")

    class Subset(Dataset):
        def __init__(self, b, i): self.b = b; self.i = list(i)
        def __len__(self): return len(self.i)
        def __getitem__(self, k): return self.b[self.i[k]]

    train_loader = DataLoader(Subset(dataset, tr_idx), batch_size=batch_size,
                               shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(Subset(dataset, va_idx), batch_size=batch_size,
                               shuffle=False, num_workers=0, pin_memory=True, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = KronosTokenizer.from_pretrained(pretrained_tokenizer_path).to(device).eval()
    for p in tokenizer.parameters(): p.requires_grad = False
    model = Kronos.from_pretrained(pretrained_predictor_path).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[kronos.ft]   model params={n_params:,}  device={device}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                steps_per_epoch=max(1, len(train_loader)), epochs=epochs,
                pct_start=0.05, div_factor=10)

    best_val = float("inf")
    for epoch in range(epochs):
        ep_t = time.time()
        model.train()
        run, nb = 0.0, 0
        for batch_idx, (x, ts) in enumerate(train_loader):
            x, ts = x.to(device, non_blocking=True), ts.to(device, non_blocking=True)
            with torch.no_grad():
                tok0, tok1 = tokenizer.encode(x, half=True)
            logits = model(tok0[:, :-1], tok1[:, :-1], ts[:, :-1, :])
            loss, _, _ = model.head.compute_loss(logits[0], logits[1], tok0[:, 1:], tok1[:, 1:])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            opt.step(); sched.step()
            run += loss.item(); nb += 1
            if (batch_idx + 1) % 50 == 0:
                print(f"  ep {epoch+1} step {batch_idx+1}/{len(train_loader)}  loss={loss.item():.4f}")
        # val
        model.eval()
        vrun, vnb = 0.0, 0
        with torch.no_grad():
            for x, ts in val_loader:
                x, ts = x.to(device, non_blocking=True), ts.to(device, non_blocking=True)
                tok0, tok1 = tokenizer.encode(x, half=True)
                logits = model(tok0[:, :-1], tok1[:, :-1], ts[:, :-1, :])
                loss, _, _ = model.head.compute_loss(logits[0], logits[1], tok0[:, 1:], tok1[:, 1:])
                vrun += loss.item(); vnb += 1
        avg_t = run / max(1, nb); avg_v = vrun / max(1, vnb)
        print(f"[kronos.ft] ep {epoch+1}/{epochs}  train={avg_t:.4f}  val={avg_v:.4f}  dt={(time.time()-ep_t)/60:.1f}min")
        if avg_v < best_val:
            best_val = avg_v
            best_dir = save_dir / "best_model"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            print(f"  [SAVE] best val {best_val:.4f} -> {best_dir}")
    return save_dir / "best_model"


def train_kronos_family(
    panel: pd.DataFrame,
    splits: pd.DataFrame,
    ohlc_path: Path,
    kronos_cfg: dict,
    targets: set,                    # subset of {"Kronos_zeroshot_raw", "Kronos_zeroshot_cal", "Kronos_finetuned_raw", "Kronos_finetuned_cal"}
    output_dir: Path,                # for fine-tune checkpoint
    kronos_repo_path: str | None,
    target_col: str = "target_5d",
) -> dict[str, pd.DataFrame]:
    """Run requested Kronos variants. Calibrated variants are produced from
    the raw counterpart, so requesting *_cal automatically computes the raw too."""
    out = {}

    # Zero-shot raw + cal
    need_zs = any(t.startswith("Kronos_zeroshot") for t in targets)
    if need_zs:
        print(f"\n[kronos] === Zero-shot inference ===")
        df_zs_raw = kronos_predict(
            panel=panel, splits=splits, ohlc_path=ohlc_path,
            kronos_cfg=kronos_cfg, model_name="Kronos_zeroshot_raw",
            kronos_repo_path=kronos_repo_path,
            pretrained_predictor_path=kronos_cfg.get("pretrained_predictor", "NeoQuasar/Kronos-small"),
            pretrained_tokenizer_path=kronos_cfg.get("pretrained_tokenizer", "NeoQuasar/Kronos-Tokenizer-base"),
            target_col=target_col,
        )
        if "Kronos_zeroshot_raw" in targets:
            out["Kronos_zeroshot_raw"] = df_zs_raw
        if "Kronos_zeroshot_cal" in targets:
            df_cal = ridge_calibrate_per_fold_asset(df_zs_raw, alpha=1.0, min_view_obs=30)
            df_cal["model"] = "Kronos_zeroshot_cal"
            out["Kronos_zeroshot_cal"] = df_cal

    # Fine-tuned raw + cal
    need_ft = any(t.startswith("Kronos_finetuned") for t in targets)
    if need_ft:
        print(f"\n[kronos] === Fine-tuning (pooled, leakage-free) ===")
        cutoff_date = pd.Timestamp(kronos_cfg.get("ft_cutoff_date", "2023-04-24"))
        best_ckpt = fine_tune_kronos(
            ohlc_path=ohlc_path, output_dir=output_dir,
            cutoff_date=cutoff_date, kronos_cfg=kronos_cfg,
            kronos_repo_path=kronos_repo_path,
        )
        print(f"\n[kronos] === Fine-tuned inference ===")
        df_ft_raw = kronos_predict(
            panel=panel, splits=splits, ohlc_path=ohlc_path,
            kronos_cfg=kronos_cfg, model_name="Kronos_finetuned_raw",
            kronos_repo_path=kronos_repo_path,
            pretrained_predictor_path=str(best_ckpt),
            pretrained_tokenizer_path=kronos_cfg.get("pretrained_tokenizer", "NeoQuasar/Kronos-Tokenizer-base"),
            target_col=target_col,
        )
        if "Kronos_finetuned_raw" in targets:
            out["Kronos_finetuned_raw"] = df_ft_raw
        if "Kronos_finetuned_cal" in targets:
            df_cal = ridge_calibrate_per_fold_asset(df_ft_raw, alpha=1.0, min_view_obs=30)
            df_cal["model"] = "Kronos_finetuned_cal"
            out["Kronos_finetuned_cal"] = df_cal

    return out
