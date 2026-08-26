"""
compute_mu_bl_eval.py
=====================
Recomputes BL posterior expected returns mu_BL (and per-(model, fold, date, asset)
attribution) reusing the exact same math as bl_modeling.py, and pairs each mu_BL_it
with the realized h-day forward return r_realized_it (from the dataset's
`target_<h>d` column). Outputs a long-form CSV that downstream reports can use
to compute RMSE(mu_BL, r_realized), MAE, sign accuracy, etc.

This is an evaluation-only pass — it does NOT re-run MVO or recompute portfolio
metrics. Only the BL posterior mean vector is recomputed per rebalance date.

Output: outputs/<bl_outputs_dir>/mu_bl_eval.csv  with columns
        [model, omega_type, tau_name, fold_id, date, asset, mu_bl, y_pred, y_realized,
         pi, nrmse, sigma2]

Usage:
  python compute_mu_bl_eval.py --config config_63dlong_hpo.yaml \
      [--omega Robust] [--tau 1_over_T]
"""
from __future__ import annotations
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))

# reuse the exact same BL math + data loading as the main pipeline
from bl_modeling import (
    load_panels, load_tnx, ledoit_wolf_horizon_cov, implied_lambda,
    per_asset_nrmse, bl_posterior,
)
from lib.data_io import load_dataset, build_asset_panel, build_expanding_walk_forward_splits


def evaluate_mu_bl_for_model(
    model_name: str,
    Q_panel: pd.DataFrame,        # fold's prediction wide table indexed by date
    actual_panel: pd.DataFrame,   # realized target panel indexed by date (full history)
    daily_rets: pd.DataFrame,
    weights_panel: pd.DataFrame,
    rf_daily: pd.Series,
    splits_row,                    # itertuples row for this fold
    cfg: dict,
    omega_type: str,
    tau_name: str,
    tau_value: float,
) -> list:
    """Return list of dict rows (one per (date, asset)) with mu_BL + realized."""
    bl = cfg["bl"]
    assets = cfg["assets"]
    T_win = bl["T_win"]; rebal_days = bl["rebal_days"]
    horizon_days = bl["horizon_days"]
    eps = bl["epsilon_nrmse"]; lam_floor = bl["lambda_floor"]

    rows = []
    all_dates = daily_rets.index
    ts0, ts1 = pd.Timestamp(splits_row.test_start), pd.Timestamp(splits_row.test_end)
    test_dates = all_dates[(all_dates >= ts0) & (all_dates <= ts1)]
    if len(test_dates) == 0:
        return rows
    rebal_dates = test_dates[list(range(0, len(test_dates), rebal_days))]

    # time-varying universe support: identify per-date active subset
    min_active = cfg.get("universe", {}).get("min_active_assets", 1)

    for t in rebal_dates:
        t_pos = all_dates.get_loc(t)
        win_start_pos = t_pos - T_win
        if win_start_pos < 0:
            continue
        win_dates = all_dates[win_start_pos:t_pos]

        # --- determine active subset (non-NaN weight + non-NaN view if not NoView) ---
        w_mkt_full = weights_panel.loc[t, assets].values.astype(float)
        active = ~np.isnan(w_mkt_full) & (w_mkt_full > 0)
        if omega_type != "NoView":
            if t not in Q_panel.index: continue
            Q_full = Q_panel.loc[t, assets].values.astype(float)
            active = active & ~np.isnan(Q_full)
        if active.sum() < min_active: continue
        active_idx = np.where(active)[0]
        n_a = len(active_idx)

        # --- Σ on active subset ---
        R_d_full = daily_rets.loc[win_dates, assets].values
        R_d_full = np.where(np.isnan(R_d_full), 0.0, R_d_full)
        R_d = R_d_full[:, active_idx]
        sigma = ledoit_wolf_horizon_cov(R_d, horizon_days)
        sigma2 = np.diag(sigma)

        # --- w_mkt on active, renormalized ---
        w_mkt = w_mkt_full[active_idx]
        s = w_mkt.sum()
        w_mkt = w_mkt / s if s > 0 else np.ones(n_a) / n_a

        R_m = R_d @ w_mkt
        R_f = rf_daily.reindex(win_dates).ffill().fillna(0.0).values
        lam = implied_lambda(R_m, R_f, lam_floor)
        pi = lam * sigma @ w_mkt

        if omega_type == "NoView":
            mu_bl = pi
            Q = np.full(n_a, np.nan)
            nrmse_eff = np.full(n_a, np.nan)
        else:
            Q = Q_full[active_idx]
            nrmse_end_pos = t_pos - horizon_days
            nrmse_start_pos = max(0, nrmse_end_pos - T_win)
            nrmse_win_dates = all_dates[nrmse_start_pos:nrmse_end_pos]
            pred_hist_full = Q_panel.reindex(nrmse_win_dates)[assets].values
            actu_hist_full = actual_panel.reindex(nrmse_win_dates)[assets].values
            pred_hist = pred_hist_full[:, active_idx]
            actu_hist = actu_hist_full[:, active_idx]
            mask = np.isnan(pred_hist) | np.isnan(actu_hist)
            pred_hist = np.where(mask, np.nan, pred_hist)
            actu_hist = np.where(mask, np.nan, actu_hist)
            n_valid = (~mask).sum(axis=0)
            nrmse = np.where(n_valid >= 5, per_asset_nrmse(actu_hist, pred_hist), 1.0)
            nrmse_eff = np.maximum(nrmse, eps)
            if omega_type == "Main":
                omega_diag = sigma2 * (nrmse_eff ** 2)
            else:  # Robust
                omega_diag = tau_value * sigma2 * (nrmse_eff ** 2)
            mu_bl = bl_posterior(tau_value, sigma, pi, omega_diag, Q)

        # realized: the target_<h>d at decision date t (already a forward h-day return)
        if t in actual_panel.index:
            y_real_full = actual_panel.loc[t, assets].values.astype(float)
        else:
            y_real_full = np.full(len(assets), np.nan)
        y_real = y_real_full[active_idx]

        # emit one row per active asset only
        for k, ai in enumerate(active_idx):
            rows.append({
                "model": model_name,
                "omega_type": omega_type,
                "tau_name": tau_name,
                "fold_id": int(splits_row.fold_id),
                "date": t,
                "asset": assets[ai],
                "mu_bl": float(mu_bl[k]),
                "pi": float(pi[k]),
                "y_pred": float(Q[k]) if not np.isnan(Q[k]) else np.nan,
                "y_realized": float(y_real[k]) if not np.isnan(y_real[k]) else np.nan,
                "nrmse": float(nrmse_eff[k]) if not np.isnan(nrmse_eff[k]) else np.nan,
                "sigma2": float(sigma2[k]),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--omega", type=str, default="Robust", choices=["Main", "Robust", "NoView"])
    ap.add_argument("--tau", type=str, default="1_over_T",
                    help="tau name as in cfg.bl.taus (e.g. '1_over_T', '0.025', '0.05')")
    ap.add_argument("--also_noview", action="store_true",
                    help="also compute the NoView baseline (mu_bl = pi)")
    args = ap.parse_args()

    project_root = THIS
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = project_root / cfg["paths"]["bl_outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[mu_bl] loading data...")
    prices, daily_rets, weights_panel = load_panels(cfg, project_root)
    rf_daily = load_tnx(cfg, project_root, daily_rets.index.min(), daily_rets.index.max())
    rf_daily = rf_daily.reindex(daily_rets.index).ffill().fillna(0.0)

    target_prefix = cfg["predict"].get("target_prefix", "Return_5d_")
    target_col    = cfg["predict"].get("target_col", "target_5d")
    print(f"[mu_bl] horizon={cfg['bl']['horizon_days']}d  target={target_col}")
    raw = load_dataset(project_root / cfg["paths"]["dataset_csv"], date_col="Date")
    panel = build_asset_panel(raw, date_col="Date", target_prefix=target_prefix,
                               target_name=target_col, include_shared=False,
                               include_close=False, dropna_target=True)
    wf = cfg["walk_forward"]
    splits = build_expanding_walk_forward_splits(
        panel, wf["initial_train_days"], wf["view_build_days"],
        wf["test_days"], wf["step_days"], date_col="date"
    )
    actual_panel = panel.pivot(index="date", columns="asset", values=target_col)
    # add NaN columns for assets in cfg that are absent from the panel
    # (delisted / no-target tickers in time-varying universe)
    for a in cfg["assets"]:
        if a not in actual_panel.columns: actual_panel[a] = np.nan
    actual_panel = actual_panel[cfg["assets"]]
    actual_panel.index = pd.to_datetime(actual_panel.index)

    pred_path = project_root / cfg["paths"]["all_predictions_out"]
    preds = pd.read_parquet(pred_path)
    preds["date"] = pd.to_datetime(preds["date"])
    enabled = {e["name"] for e in cfg["models"] if e.get("include", True)}
    preds = preds[preds["model"].isin(enabled)]
    models = sorted(preds["model"].unique())
    print(f"[mu_bl] {len(preds):,} prediction rows, {len(models)} models, {len(splits)} folds")

    # resolve tau value
    taus = {t["name"]: float(t["value"]) for t in cfg["bl"]["taus"]}
    if args.omega != "NoView" and args.tau not in taus:
        raise SystemExit(f"unknown tau '{args.tau}'; available: {list(taus)}")
    tau_value = taus.get(args.tau, 1.0 / float(wf.get("test_days", 252)))

    # build Q_by_fold per model
    def Q_by_fold_for(model_name):
        sub = preds[preds["model"] == model_name]
        out = {}
        for fid, g in sub.groupby("fold_id"):
            wide = g.pivot_table(index="date", columns="asset", values="y_pred", aggfunc="first")
            for a in cfg["assets"]:
                if a not in wide.columns:
                    wide[a] = np.nan
            wide = wide[cfg["assets"]]
            wide.index = pd.to_datetime(wide.index)
            out[int(fid)] = wide
        return out

    cfgs_to_run = [(args.omega, args.tau, tau_value)]
    if args.also_noview:
        cfgs_to_run.append(("NoView", args.tau, tau_value))

    all_rows = []
    t0 = time.time()
    for model_name in models:
        Q_by_fold = Q_by_fold_for(model_name)
        for omega_type, tau_name, tau_val in cfgs_to_run:
            if omega_type == "NoView":
                # NoView is model-agnostic; compute once under model="NoView"
                continue
            for sr in splits.itertuples(index=False):
                Q_panel = Q_by_fold.get(int(sr.fold_id))
                if Q_panel is None:
                    continue
                rows = evaluate_mu_bl_for_model(
                    model_name, Q_panel, actual_panel, daily_rets, weights_panel,
                    rf_daily, sr, cfg, omega_type, tau_name, tau_val,
                )
                all_rows.extend(rows)
        print(f"  [{model_name}] done  ({time.time()-t0:.1f}s elapsed)")

    if args.also_noview:
        # NoView: model-agnostic baseline, mu_BL = pi. Use first model's fold panel
        # just to enumerate rebalance dates (does not affect mu_BL).
        Q_by_fold = Q_by_fold_for(models[0])
        for sr in splits.itertuples(index=False):
            Q_panel = Q_by_fold.get(int(sr.fold_id))
            if Q_panel is None:
                continue
            rows = evaluate_mu_bl_for_model(
                "NoView", Q_panel, actual_panel, daily_rets, weights_panel,
                rf_daily, sr, cfg, "NoView", "1_over_T", 1.0/252.0,
            )
            all_rows.extend(rows)
        print(f"  [NoView] done  ({time.time()-t0:.1f}s elapsed)")

    out = pd.DataFrame(all_rows)
    fp = out_dir / "mu_bl_eval.csv"
    out.to_csv(fp, index=False)
    print(f"[mu_bl] wrote {fp}  ({len(out):,} rows)  total {time.time()-t0:.1f}s")

    # quick summary
    print()
    print("=== μ_BL vs realized return: RMSE / MAE / sign_acc per model ===")
    has = out.dropna(subset=["y_realized", "mu_bl"]).copy()
    has["err"] = has["mu_bl"] - has["y_realized"]
    has["sq"] = has["err"] ** 2
    has["abs"] = has["err"].abs()
    has["sign_ok"] = np.sign(has["mu_bl"]) == np.sign(has["y_realized"])
    summary = (has.groupby(["model", "omega_type"])
               .agg(rmse_mu=("sq", lambda s: float(np.sqrt(s.mean()))),
                    mae_mu=("abs", "mean"),
                    sign_acc_mu=("sign_ok", "mean"),
                    n=("err", "size"))
               .reset_index()
               .sort_values("rmse_mu"))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
