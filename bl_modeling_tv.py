"""bl_modeling_tv.py — Black–Litterman with TIME-VARYING universe.

Only `run_single_bl` differs from `bl_modeling.py`: at each rebalance date t,
we identify the *active* asset subset (the tickers that have both non-NaN
market-cap weight and non-NaN forecast) and run the entire BL math on that
subset. This is mandatory when feeding historical DJ30 / SP500 universes
where the active member set changes over time.

All other plumbing (data loading, walk-forward splits, leaderboard write)
is imported verbatim from bl_modeling.py.

Usage:
  python bl_modeling_tv.py --config config_63d_hpo_dj30.yaml
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))

# Reuse all primitives from bl_modeling
from bl_modeling import (
    load_panels, load_tnx,
    ledoit_wolf_horizon_cov, implied_lambda, per_asset_nrmse,
    bl_posterior, solve_mvo, fold_metrics,
)
from lib.data_io import (
    load_dataset, build_asset_panel, build_expanding_walk_forward_splits,
)


def run_single_bl_tv(Q_by_fold, actual_by_fold, daily_rets, weights_panel, rf_daily,
                      splits, tau, omega_type, cfg):
    """Time-varying universe variant of run_single_bl.

    At each rebalance date t:
      1. Compute active_mask = non-NaN weight AND (NoView OR non-NaN view)
      2. Filter Σ, w_mkt, π, NRMSE, Ω, Q to active subset
      3. Solve BL+MVO on active subset
      4. Pad weights back to full asset list with zeros for inactive
    """
    bl = cfg["bl"]
    assets = cfg["assets"]
    T_win = bl["T_win"]; rebal_days = bl["rebal_days"]
    horizon_days = bl["horizon_days"]
    eps = bl["epsilon_nrmse"]; lam_floor = bl["lambda_floor"]
    min_active = cfg.get("universe", {}).get("min_active_assets", 5)

    fold_rows = []
    all_dates = daily_rets.index
    for sr in splits.itertuples(index=False):
        fid = int(sr.fold_id)
        Q_panel = Q_by_fold.get(fid)
        if Q_panel is None and omega_type != "NoView":
            continue
        actual_5d_panel = actual_by_fold.get(fid)

        ts0, ts1 = pd.Timestamp(sr.test_start), pd.Timestamp(sr.test_end)
        test_dates = all_dates[(all_dates >= ts0) & (all_dates <= ts1)]
        if len(test_dates) == 0: continue

        rebal_dates = test_dates[list(range(0, len(test_dates), rebal_days))]
        port_daily_rets, port_daily_rf = [], []
        n_skipped_under_min = 0

        for t in rebal_dates:
            t_pos = all_dates.get_loc(t)
            hold_end_pos = min(t_pos + rebal_days, all_dates.get_loc(test_dates[-1]) + 1)
            hold_dates = all_dates[t_pos:hold_end_pos]
            if len(hold_dates) == 0: continue
            win_start_pos = t_pos - T_win
            if win_start_pos < 0: continue
            win_dates = all_dates[win_start_pos:t_pos]

            # ---- determine active subset ------------------------------------
            w_mkt_full = weights_panel.loc[t, assets].values.astype(float)
            active = ~np.isnan(w_mkt_full) & (w_mkt_full > 0)
            if omega_type != "NoView":
                if t not in Q_panel.index: continue
                Q_full = Q_panel.loc[t, assets].values.astype(float)
                active = active & ~np.isnan(Q_full)
            if active.sum() < min_active:
                n_skipped_under_min += 1
                continue

            active_idx = np.where(active)[0]
            n_a = len(active_idx)

            # ---- Σ over active subset ---------------------------------------
            R_d_full = daily_rets.loc[win_dates, assets].values
            R_d_full = np.where(np.isnan(R_d_full), 0.0, R_d_full)
            R_d = R_d_full[:, active_idx]
            sigma = ledoit_wolf_horizon_cov(R_d, horizon_days)
            sigma2 = np.diag(sigma)

            # ---- w_mkt over active subset, renormalised --------------------
            w_mkt = w_mkt_full[active_idx]
            s = w_mkt.sum()
            w_mkt = w_mkt / s if s > 0 else np.ones(n_a) / n_a

            R_m = R_d @ w_mkt
            R_f = rf_daily.reindex(win_dates).ffill().fillna(0.0).values
            lam = implied_lambda(R_m, R_f, lam_floor)
            pi = lam * sigma @ w_mkt

            # ---- BL posterior on active subset -----------------------------
            if omega_type == "NoView":
                mu_BL = pi
            else:
                Q = Q_full[active_idx]
                # NRMSE on active subset (look-ahead-safe lagged window)
                nrmse_end_pos = t_pos - horizon_days
                nrmse_start_pos = max(0, nrmse_end_pos - T_win)
                nrmse_win_dates = all_dates[nrmse_start_pos:nrmse_end_pos]
                pred_hist_full = Q_panel.reindex(nrmse_win_dates)[assets].values
                actu_hist_full = actual_5d_panel.reindex(nrmse_win_dates)[assets].values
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
                    omega_diag = tau * sigma2 * (nrmse_eff ** 2)
                mu_BL = bl_posterior(tau, sigma, pi, omega_diag, Q)

            # ---- MVO on active subset, pad back ----------------------------
            w_opt_a = solve_mvo(mu_BL, sigma, lam, bl["mvo"])
            w_opt = np.zeros(len(assets))
            w_opt[active_idx] = w_opt_a

            # ---- daily P&L (NaN returns -> 0 contribution) ----------------
            hold_r = daily_rets.loc[hold_dates, assets].values
            hold_r = np.where(np.isnan(hold_r), 0.0, hold_r)
            day_port = hold_r @ w_opt
            day_rf = rf_daily.reindex(hold_dates).ffill().fillna(0.0).values
            port_daily_rets.extend(day_port.tolist())
            port_daily_rf.extend(day_rf.tolist())

        if len(port_daily_rets) == 0:
            continue
        m = fold_metrics(np.array(port_daily_rets), np.array(port_daily_rf))
        m["fold_id"] = fid
        m["n_skipped"] = n_skipped_under_min
        fold_rows.append(m)
    return pd.DataFrame(fold_rows)


# --------------------------------------------------------------------------
# driver — mirror bl_modeling.main() with run_single_bl_tv substituted
# --------------------------------------------------------------------------
def main():
    t_total = time.time()
    parser = argparse.ArgumentParser(description="BL with time-varying universe.")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = THIS / cfg["paths"]["bl_outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. data + splits
    print("[INFO] loading dataset (time-varying universe mode)...")
    prices, daily_rets, weights_panel = load_panels(cfg, THIS)
    print(f"   prices: {prices.shape}  daily rets: {daily_rets.shape}  weights: {weights_panel.shape}")
    print(f"   date range: {daily_rets.index.min().date()} -> {daily_rets.index.max().date()}")
    # quick diagnostic: active counts at first/middle/last
    n_assets = weights_panel.shape[1]
    active_first = int((~weights_panel.iloc[0].isna()).sum())
    active_mid   = int((~weights_panel.iloc[len(weights_panel)//2].isna()).sum())
    active_last  = int((~weights_panel.iloc[-1].isna()).sum())
    print(f"   active members: first={active_first} mid={active_mid} last={active_last} (of {n_assets} ever-member)")

    rf_daily = load_tnx(cfg, THIS, daily_rets.index.min(), daily_rets.index.max())
    rf_daily = rf_daily.reindex(daily_rets.index).ffill().fillna(0.0)

    target_prefix = cfg["predict"].get("target_prefix", "Return_5d_")
    target_col    = cfg["predict"].get("target_col", "target_5d")
    print(f"[INFO] horizon={cfg['bl']['horizon_days']}d  target={target_col}")
    raw = load_dataset(THIS / cfg["paths"]["dataset_csv"], date_col="Date")
    panel = build_asset_panel(raw, date_col="Date", target_prefix=target_prefix,
                               target_name=target_col, include_shared=False,
                               include_close=False, dropna_target=True)
    wf = cfg["walk_forward"]
    splits = build_expanding_walk_forward_splits(
        panel, wf["initial_train_days"], wf["view_build_days"],
        wf["test_days"], wf["step_days"], date_col="date"
    )
    print(f"[INFO] {len(splits)} folds  "
          f"(initial_train={wf['initial_train_days']}d, view={wf['view_build_days']}d, "
          f"test={wf['test_days']}d, step={wf['step_days']}d)")

    actual_5d = panel.pivot(index="date", columns="asset", values=target_col)
    # ensure all configured assets are columns (NaN for absent)
    for a in cfg["assets"]:
        if a not in actual_5d.columns: actual_5d[a] = np.nan
    actual_5d = actual_5d[cfg["assets"]]
    actual_5d.index = pd.to_datetime(actual_5d.index)
    actual_by_fold = {int(fid): actual_5d for fid in splits["fold_id"].unique()}

    # 2. predictions
    pred_path = THIS / cfg["paths"]["all_predictions_out"]
    if not pred_path.exists():
        raise SystemExit(f"[ERROR] {pred_path} not found. Run predict.py first.")
    print(f"[INFO] loading consolidated predictions: {pred_path.name}")
    preds = pd.read_parquet(pred_path)
    preds["date"] = pd.to_datetime(preds["date"])
    enabled = {e["name"] for e in cfg["models"] if e.get("include", True)}
    preds = preds[preds["model"].isin(enabled)]
    models = sorted(preds["model"].unique())
    print(f"   {len(preds):,} rows, {len(models)} models enabled")

    def build_Q_by_fold(sub):
        out = {}
        for fid, g in sub.groupby("fold_id"):
            wide = g.pivot_table(index="date", columns="asset", values="y_pred", aggfunc="first")
            for a in cfg["assets"]:
                if a not in wide.columns: wide[a] = np.nan
            wide = wide[cfg["assets"]]
            wide.index = pd.to_datetime(wide.index)
            out[int(fid)] = wide
        return out

    taus = cfg["bl"]["taus"]
    omega_types = cfg["bl"]["omega_types"]
    print(f"\n[INFO] grid: {len(models)} models x {len(omega_types)} omega x {len(taus)} tau = "
          f"{len(models)*len(omega_types)*len(taus)} runs"
          f"{', + NoView baseline' if cfg['bl']['include_noview_baseline'] else ''}")

    all_summary = []
    empty_Q_by_fold = {int(fid): None for fid in splits["fold_id"].unique()}

    if cfg["bl"]["include_noview_baseline"]:
        for t in taus:
            cfg_name = f"NoView_tau_{t['name']}"
            t0 = time.time()
            fold_df = run_single_bl_tv(empty_Q_by_fold, actual_by_fold, daily_rets,
                                        weights_panel, rf_daily, splits,
                                        t["value"], "NoView", cfg)
            fold_df["model"] = "NoView"; fold_df["config"] = cfg_name
            all_summary.append(fold_df)
            print(f"  [{cfg_name}]  Sharpe folds={fold_df['sharpe'].round(3).tolist()}  ({time.time()-t0:.1f}s)")

    for mi, model_name in enumerate(models):
        sub = preds[preds["model"] == model_name][["fold_id", "date", "asset", "y_pred"]]
        Q_by_fold = build_Q_by_fold(sub)
        for omega_type in omega_types:
            t_om = time.time()
            for t in taus:
                cfg_name = f"{omega_type}_tau_{t['name']}"
                fold_df = run_single_bl_tv(Q_by_fold, actual_by_fold, daily_rets,
                                            weights_panel, rf_daily, splits,
                                            t["value"], omega_type, cfg)
                fold_df["model"] = model_name; fold_df["config"] = cfg_name
                all_summary.append(fold_df)
            print(f"  [{mi+1:>2}/{len(models)}] {model_name:<32} omega={omega_type:<6}  ({time.time()-t_om:.1f}s)")

    summary = pd.concat(all_summary, ignore_index=True)
    cols = ["model", "config", "fold_id", "sharpe", "total_return", "ann_return", "vol", "mdd", "n_days"]
    if "n_skipped" in summary.columns: cols.append("n_skipped")
    summary = summary[cols]
    summary_path = out_dir / "bl_nrmse_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\n[INFO] wrote per-fold summary -> {summary_path}  ({len(summary):,} rows)")

    leader = (summary.groupby(["model", "config"])
              .agg(mean_sharpe=("sharpe", "mean"),
                    sd_sharpe=("sharpe", "std"),
                    mean_tr=("total_return", "mean"),
                    mean_ann_return=("ann_return", "mean"),
                    mean_vol=("vol", "mean"),
                    mean_mdd=("mdd", "mean"),
                    n_folds=("fold_id", "count"))
              .round(4).reset_index()
              .sort_values("mean_sharpe", ascending=False).reset_index(drop=True))
    leader_path = out_dir / "bl_nrmse_leaderboard.csv"
    leader.to_csv(leader_path, index=False)
    print(f"[INFO] wrote leaderboard -> {leader_path}")

    print("\n" + "=" * 100)
    print("BL-NRMSE Leaderboard (top 20 by mean Sharpe across folds) — Time-Varying Universe")
    print("=" * 100)
    print(leader.head(20).to_string(index=False))
    print(f"\n[INFO] total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
