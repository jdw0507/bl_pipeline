from __future__ import annotations

"""
new_try/run_kronos_finetuned.py
================================
Run the FINE-TUNED Kronos-small (US daily, lookback=400, predict=5) on the
5-fold expanding setup, with Ridge calibration per (fold, asset) on
view_build.  Mirror of run_kronos_expanding.py but uses the local fine-tuned
checkpoint instead of NeoQuasar/Kronos-small.

Fine-tuned checkpoint: kronos/finetune_us/finetuned/Kronos-small-us-daily/best_model
Tokenizer: NeoQuasar/Kronos-Tokenizer-base (frozen during fine-tuning, reused)

Inference uses the SAME HPO best params as zero-shot Kronos for a fair
delta:  sample_count=5, T=0.759, top_p=0.892, lookback=400.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS.parent))
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(THIS.parent / "kronos" / "Kronos_repo"))

from src.data.csv_adapter import load_final_clean_result, build_asset_panel
from src.data.splitters import slice_by_split
from model import Kronos, KronosTokenizer, KronosPredictor

from _bl_runner import run_bl
from run_expanding_pipeline import build_expanding_walk_forward_splits, quick_metrics


DATASET_PATH = "bl_v3_dataset.csv"
OHLC_PARQUET = THIS.parent / "kronos" / "data" / "ohlc_all.parquet"
HPO_PATH     = THIS.parent / "kronos" / "outputs" / "best_inference_params.json"
FT_PATH      = THIS.parent / "kronos" / "finetune_us" / "finetuned" / "Kronos-small-us-daily" / "best_model"
OUT_DIR      = THIS / "outputs" / "expanding" / "kronos_finetuned_5fold"

INITIAL_TRAIN_DAYS = 2520
VIEW_BUILD_DAYS    = 252
TEST_DAYS          = 84
STEP_DAYS          = 84

HORIZON_DAYS = 5
BATCH_SIZE   = 64
MAX_CONTEXT  = 512


def build_asset_lookups(ohlc_df):
    out = {}
    for sym, g in ohlc_df.groupby("symbol"):
        g = g.sort_values("timestamps").reset_index(drop=True)
        g["date_only"] = g["timestamps"].dt.normalize()
        out[sym] = g
    return out


def collect_unique_inputs(splits, panel, asset_lookups, lookback):
    pair_to_index, inputs, missing = {}, [], []
    for sr in splits.itertuples(index=False):
        parts = slice_by_split(panel, pd.Series(sr._asdict()), date_col="date")
        for split_name in ("view_build", "test"):
            sub = parts[split_name][["date", "asset"]].drop_duplicates()
            for _, row in sub.iterrows():
                key = (row["asset"], pd.Timestamp(row["date"]).normalize())
                if key in pair_to_index: continue
                asset, date = key
                if asset not in asset_lookups:
                    missing.append(key); continue
                g = asset_lookups[asset]
                idxs = np.where(g["date_only"].values <= date)[0]
                if len(idxs) == 0 or idxs[-1] + 1 < lookback:
                    missing.append(key); continue
                end_pos = idxs[-1] + 1
                start_pos = end_pos - lookback
                if start_pos < 0:
                    missing.append(key); continue
                window = g.iloc[start_pos:end_pos]
                x_df = window[["open", "high", "low", "close"]].reset_index(drop=True)
                x_ts = window["timestamps"].reset_index(drop=True)
                last_ts = x_ts.iloc[-1]
                y_ts = pd.Series(pd.bdate_range(start=last_ts + pd.Timedelta(days=1), periods=HORIZON_DAYS))
                pair_to_index[key] = len(inputs)
                inputs.append((asset, date, x_df, x_ts, y_ts, float(window["close"].iloc[-1])))
    return inputs, pair_to_index, missing


def batched_predict(predictor, inputs, batch_size, pred_len, T, top_p, sample_count):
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


def calibrate_per_fold_asset(per_pred, ridge_alpha=1.0):
    out = per_pred.copy()
    out["y_pred_cal"] = np.nan
    for (fid, asset), g in out.groupby(["fold_id", "asset"]):
        view = g[(g["evaluation_split"] == "view_build") & g["y_pred"].notna() & g["y_true"].notna()]
        if len(view) < 30: continue
        ridge = Ridge(alpha=ridge_alpha, fit_intercept=True)
        ridge.fit(view["y_pred"].values.reshape(-1, 1), view["y_true"].values)
        mask = (out["fold_id"] == fid) & (out["asset"] == asset) & out["y_pred"].notna()
        out.loc[mask, "y_pred_cal"] = ridge.predict(out.loc[mask, "y_pred"].values.reshape(-1, 1))
    out["y_pred"] = out["y_pred_cal"]
    out = out.drop(columns=["y_pred_cal"])
    out["valid_pair"]   = out["y_true"].notna() & out["y_pred"].notna()
    out["error"]        = np.where(out["valid_pair"], out["y_pred"] - out["y_true"], np.nan)
    out["abs_error"]    = np.where(out["valid_pair"], np.abs(out["error"]), np.nan)
    out["sq_error"]     = np.where(out["valid_pair"], out["error"] ** 2, np.nan)
    out["true_sign"]    = np.where(out["valid_pair"], np.sign(out["y_true"]), np.nan)
    out["pred_sign"]    = np.where(out["valid_pair"], np.sign(out["y_pred"]), np.nan)
    out["correct_sign"] = np.where(out["valid_pair"], out["true_sign"] == out["pred_sign"], np.nan)
    return out


def main():
    t_total = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not FT_PATH.exists():
        raise SystemExit(f"Fine-tuned checkpoint not found: {FT_PATH}  (run fine_tune_kronos.py first)")

    # 1. Load HPO best params (reuse zero-shot Kronos HPO so the comparison is fair)
    with open(HPO_PATH) as f:
        best = json.load(f)
    params = best["best_params"]
    sample_count = params["sample_count"]
    T = params["T"]; top_p = params["top_p"]; lookback = params["lookback"]
    print(f"[INFO] HPO params: sample_count={sample_count}, T={T:.3f}, top_p={top_p:.3f}, lookback={lookback}")
    print(f"[INFO] fine-tuned checkpoint: {FT_PATH}")

    # 2. Data
    ohlc_all = pd.read_parquet(OHLC_PARQUET)
    ohlc_all["timestamps"] = pd.to_datetime(ohlc_all["timestamps"])
    asset_lookups = build_asset_lookups(ohlc_all)

    raw = load_final_clean_result(DATASET_PATH, date_col="Date")
    panel = build_asset_panel(raw, target_prefix="Return_5d_", target_name="target_5d",
                               include_shared=False, include_close=False, dropna_target=True)
    splits = build_expanding_walk_forward_splits(
        panel, INITIAL_TRAIN_DAYS, VIEW_BUILD_DAYS, TEST_DAYS, STEP_DAYS, date_col="date",
    )
    print(f"[INFO] splits: {len(splits)}")

    # 3. Build unique inputs (cached as raw parquet)
    raw_parq = OUT_DIR / "per_prediction_raw.parquet"
    if raw_parq.exists():
        print(f"[SKIP] raw predictions cached at {raw_parq}")
        per_pred = pd.read_parquet(raw_parq)
    else:
        print("[INFO] collecting unique (asset, date) inputs...")
        inputs, pair_to_index, missing = collect_unique_inputs(splits, panel, asset_lookups, lookback)
        print(f"  unique inputs: {len(inputs)}  missing: {len(missing)}")

        # 4. Load Kronos (tokenizer pretrained, predictor fine-tuned)
        print("[INFO] loading Kronos-Tokenizer-base (pretrained) + fine-tuned Kronos-small...")
        tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
        model = Kronos.from_pretrained(str(FT_PATH))
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        predictor = KronosPredictor(model, tokenizer, device=device, max_context=MAX_CONTEXT)
        print(f"[INFO] device={device}")

        # 5. Predict
        print(f"[INFO] batched predict (batch_size={BATCH_SIZE}, sample_count={sample_count})...")
        torch.manual_seed(42)
        pred_dfs = batched_predict(predictor, inputs, BATCH_SIZE, HORIZON_DAYS, T, top_p, sample_count)

        # 6. Build per_prediction DataFrame
        pred_lookup = {}
        for (asset, date, _, _, _, last_close), pdf in zip(inputs, pred_dfs):
            if pdf is None or len(pdf) < HORIZON_DAYS: continue
            pred_close = float(pdf["close"].iloc[HORIZON_DAYS - 1])
            if not np.isfinite(pred_close) or last_close <= 0: continue
            pred_lookup[(asset, date)] = (pred_close / last_close) - 1.0
        print(f"  valid predictions: {len(pred_lookup)}")

        rows = []
        for sr in splits.itertuples(index=False):
            parts = slice_by_split(panel, pd.Series(sr._asdict()), date_col="date")
            for split_name in ("view_build", "test"):
                sub = parts[split_name][["date", "asset", "target_5d"]].copy()
                sub["date"] = pd.to_datetime(sub["date"])
                for _, row in sub.iterrows():
                    key = (row["asset"], row["date"].normalize())
                    rows.append({
                        "date": row["date"], "asset": row["asset"],
                        "y_pred": pred_lookup.get(key, np.nan),
                        "y_true": row["target_5d"],
                        "fold_id": sr.fold_id, "evaluation_split": split_name,
                        "model": "Kronos-small-FT-HPO",
                    })
        per_pred = pd.DataFrame(rows)
        per_pred["valid_pair"]   = per_pred["y_true"].notna() & per_pred["y_pred"].notna()
        per_pred["error"]        = np.where(per_pred["valid_pair"], per_pred["y_pred"] - per_pred["y_true"], np.nan)
        per_pred["abs_error"]    = np.where(per_pred["valid_pair"], np.abs(per_pred["error"]), np.nan)
        per_pred["sq_error"]     = np.where(per_pred["valid_pair"], per_pred["error"] ** 2, np.nan)
        per_pred["true_sign"]    = np.where(per_pred["valid_pair"], np.sign(per_pred["y_true"]), np.nan)
        per_pred["pred_sign"]    = np.where(per_pred["valid_pair"], np.sign(per_pred["y_pred"]), np.nan)
        per_pred["correct_sign"] = np.where(per_pred["valid_pair"], per_pred["true_sign"] == per_pred["pred_sign"], np.nan)
        per_pred.to_parquet(raw_parq, index=False)

    print(f"\n[INFO] Fine-tuned Kronos raw predictions:")
    quick_metrics(per_pred, "Kronos-FT raw")

    # 7. Ridge calibration per (fold, asset)
    cal_parq = OUT_DIR / "per_prediction_calibrated.parquet"
    if cal_parq.exists():
        per_pred_cal = pd.read_parquet(cal_parq)
        print(f"[SKIP] calibrated cached")
    else:
        print("\n[INFO] Ridge calibration per (fold, asset) on view_build...")
        per_pred_cal = calibrate_per_fold_asset(per_pred, ridge_alpha=1.0)
        per_pred_cal.to_parquet(cal_parq, index=False)
    quick_metrics(per_pred_cal, "Kronos-FT calibrated")

    # 8. BL backtests
    print("\n[INFO] BL backtests...")
    summaries = []
    for name, parq in [("kronos_ft_raw", raw_parq), ("kronos_ft_cal", cal_parq)]:
        agg = run_bl(per_pred_path=parq, output_dir=OUT_DIR, run_name=name,
                      horizon_days=5, rebalance_every_n_days=5, splits_override=splits)
        agg["model"] = name
        summaries.append(agg)

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(OUT_DIR / "bl_summary.csv", index=False)

    print("\n" + "=" * 100)
    print("=== Fine-tuned Kronos (5-fold expanding) -- BL leaderboard ===")
    print("=" * 100)
    cols = ["model", "strategy", "mean_sharpe_ratio", "mean_total_return",
            "mean_annualized_volatility", "mean_max_drawdown"]
    cols = [c for c in cols if c in combined.columns]
    print(combined[cols].round(4).to_string(index=False))
    print(f"\n[INFO] total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
