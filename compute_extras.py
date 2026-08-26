"""compute_extras.py
====================

For one config (any horizon, TV or fixed universe), compute and save:

  1. **Direct MVO** strategy per model — feeds raw Q forecasts straight into
     MVO with the Ledoit–Wolf Σ (no BL shrinkage). This is the classical
     "plug-in MVO with ML estimates" Michaud (1989) warns about — useful as
     a contrast to the BL+ML champion.
  2. **Turnover** for each strategy (BL champion, Direct MVO, NoView) —
     average per-rebal one-way turnover  T_t = 0.5 · Σ |w_t − w_{t-1}|,
     annualised by × (rebals per year).
  3. Per-(model, fold) Sharpe / TR / vol / MDD / turnover for each strategy.

Output:
  outputs/<bl_outputs_dir>/extras_summary.csv  (long: model, strategy, fold, ...)
  outputs/<bl_outputs_dir>/extras_leaderboard.csv  (model × strategy aggregate)

`make_report.py` picks these up to render the comparison table and chart.

Usage:
  python compute_extras.py --config config_63d_hpo_dj30_match22.yaml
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

from bl_modeling import (
    load_panels, load_tnx,
    ledoit_wolf_horizon_cov, implied_lambda, per_asset_nrmse,
    bl_posterior, solve_mvo, fold_metrics,
)
from lib.data_io import (
    load_dataset, build_asset_panel, build_expanding_walk_forward_splits,
)


def _parse_cfg_label(s: str):
    """'Robust_tau_0.05' -> ('Robust', 0.05); etc."""
    if s.startswith("Robust"):  return "Robust", 0.05    # tau-invariant
    if s.startswith("Main_tau_1_over_T"): return "Main", 1.0 / 252
    if s.startswith("Main_tau_0.025"):    return "Main", 0.025
    if s.startswith("Main_tau_0.05"):     return "Main", 0.05
    if s.startswith("NoView"):  return "NoView", 1.0 / 252
    return "Main", 0.05


def replay_three_strategies(model_name: str, best_cfg: str,
                              Q_by_fold, actual_panel,
                              daily_rets, weights_panel, rf_daily,
                              splits, cfg):
    """For one model, replay BL champion + Direct MVO + NoView in parallel.

    Returns a list of per-(strategy, fold) dicts with Sharpe/TR/vol/MDD/turnover.
    """
    bl = cfg["bl"]
    assets = cfg["assets"]
    T_win = bl["T_win"]; rebal_days = bl["rebal_days"]
    horizon_days = bl["horizon_days"]
    eps = bl["epsilon_nrmse"]; lam_floor = bl["lambda_floor"]
    min_active = cfg.get("universe", {}).get("min_active_assets", 1)
    bl_omega_type, bl_tau = _parse_cfg_label(best_cfg)

    rebals_per_year = 252.0 / rebal_days

    fold_rows = []
    all_dates = daily_rets.index

    # weights carry ACROSS folds so per-rebal turnover is well defined even
    # when each fold has only one rebal date (e.g. 63d test / 63d rebal).
    global_w_prev = {s: None for s in ("BL", "DirectMVO", "NoView")}

    for sr in splits.itertuples(index=False):
        fid = int(sr.fold_id)
        Q_panel = Q_by_fold.get(fid)
        if Q_panel is None: continue
        ts0, ts1 = pd.Timestamp(sr.test_start), pd.Timestamp(sr.test_end)
        test_dates = all_dates[(all_dates >= ts0) & (all_dates <= ts1)]
        if len(test_dates) == 0: continue
        rebal_dates = test_dates[list(range(0, len(test_dates), rebal_days))]

        # per-fold P&L accumulators
        strat_rets = {s: [] for s in ("BL", "DirectMVO", "NoView")}
        strat_rf = {s: [] for s in ("BL", "DirectMVO", "NoView")}
        strat_turnovers = {s: [] for s in ("BL", "DirectMVO", "NoView")}

        for t in rebal_dates:
            t_pos = all_dates.get_loc(t)
            hold_end = min(t_pos + rebal_days, all_dates.get_loc(test_dates[-1]) + 1)
            hold_dates = all_dates[t_pos:hold_end]
            if len(hold_dates) == 0: continue
            win_start = t_pos - T_win
            if win_start < 0: continue
            win_dates = all_dates[win_start:t_pos]

            # ---- active subset (TV-aware) -----------------------------------
            w_mkt_full = weights_panel.loc[t, assets].values.astype(float)
            active = ~np.isnan(w_mkt_full) & (w_mkt_full > 0)
            if t not in Q_panel.index: continue
            Q_full = Q_panel.loc[t, assets].values.astype(float)
            active = active & ~np.isnan(Q_full)
            if active.sum() < min_active: continue
            active_idx = np.where(active)[0]
            n_a = len(active_idx)

            # ---- Σ on active --------------------------------------------------
            R_d_full = daily_rets.loc[win_dates, assets].values
            R_d_full = np.where(np.isnan(R_d_full), 0.0, R_d_full)
            R_d = R_d_full[:, active_idx]
            sigma = ledoit_wolf_horizon_cov(R_d, horizon_days)
            sigma2 = np.diag(sigma)

            # ---- w_mkt / λ / π on active ------------------------------------
            w_mkt = w_mkt_full[active_idx]
            s_w = w_mkt.sum()
            w_mkt = w_mkt / s_w if s_w > 0 else np.ones(n_a) / n_a
            R_m = R_d @ w_mkt
            R_f = rf_daily.reindex(win_dates).ffill().fillna(0.0).values
            lam = implied_lambda(R_m, R_f, lam_floor)
            pi = lam * sigma @ w_mkt

            Q_a = Q_full[active_idx]

            # ---- BL μ on active ----------------------------------------------
            nrmse_end_pos = t_pos - horizon_days
            nrmse_start_pos = max(0, nrmse_end_pos - T_win)
            nrmse_win = all_dates[nrmse_start_pos:nrmse_end_pos]
            pred_hist = Q_panel.reindex(nrmse_win)[assets].values[:, active_idx]
            actu_hist = actual_panel.reindex(nrmse_win)[assets].values[:, active_idx]
            mask_h = np.isnan(pred_hist) | np.isnan(actu_hist)
            pred_hist = np.where(mask_h, np.nan, pred_hist)
            actu_hist = np.where(mask_h, np.nan, actu_hist)
            n_valid = (~mask_h).sum(axis=0)
            nrmse = np.where(n_valid >= 5, per_asset_nrmse(actu_hist, pred_hist), 1.0)
            nrmse_eff = np.maximum(nrmse, eps)
            if bl_omega_type == "Robust":
                omega_diag = bl_tau * sigma2 * (nrmse_eff ** 2)
            else:
                omega_diag = sigma2 * (nrmse_eff ** 2)
            mu_BL = bl_posterior(bl_tau, sigma, pi, omega_diag, Q_a)

            # ---- MVO for each strategy --------------------------------------
            mus = {"BL": mu_BL, "DirectMVO": Q_a, "NoView": pi}
            for s_name, mu in mus.items():
                w_opt_a = solve_mvo(mu, sigma, lam, bl["mvo"])
                # pad to full asset list (zeros for inactive)
                w_full = np.zeros(len(assets))
                w_full[active_idx] = w_opt_a

                # ---- turnover (one-way, vs previous rebal full vector) ----
                if global_w_prev[s_name] is not None:
                    to = 0.5 * np.sum(np.abs(w_full - global_w_prev[s_name]))
                    strat_turnovers[s_name].append(float(to))
                global_w_prev[s_name] = w_full

                # ---- daily P&L (NaN returns -> 0; inactive have weight=0) -
                hold_r = daily_rets.loc[hold_dates, assets].values
                hold_r = np.where(np.isnan(hold_r), 0.0, hold_r)
                day_port = hold_r @ w_full
                strat_rets[s_name].extend(day_port.tolist())
                rf_d = rf_daily.reindex(hold_dates).ffill().fillna(0.0).values
                strat_rf[s_name].extend(rf_d.tolist())

        # fold-level metrics for each strategy
        for s_name in ("BL", "DirectMVO", "NoView"):
            if not strat_rets[s_name]:
                continue
            m = fold_metrics(np.array(strat_rets[s_name]), np.array(strat_rf[s_name]))
            m["fold_id"] = fid
            m["model"] = model_name
            m["strategy"] = s_name
            # annualised one-way turnover
            tos = strat_turnovers[s_name]
            m["avg_oneway_turnover_per_rebal"] = float(np.mean(tos)) if tos else 0.0
            m["annual_oneway_turnover"] = m["avg_oneway_turnover_per_rebal"] * rebals_per_year
            fold_rows.append(m)
    return fold_rows


def main():
    t0_all = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    out_dir = THIS / cfg["paths"]["bl_outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # ----- data -----
    print("[extras] loading data...")
    prices, daily_rets, weights_panel = load_panels(cfg, THIS)
    rf_daily = load_tnx(cfg, THIS, daily_rets.index.min(), daily_rets.index.max())
    rf_daily = rf_daily.reindex(daily_rets.index).ffill().fillna(0.0)

    target_prefix = cfg["predict"].get("target_prefix", "Return_5d_")
    target_col    = cfg["predict"].get("target_col", "target_5d")
    raw = load_dataset(THIS / cfg["paths"]["dataset_csv"], date_col="Date")
    panel = build_asset_panel(raw, date_col="Date", target_prefix=target_prefix,
                               target_name=target_col, include_shared=False,
                               include_close=False, dropna_target=True)
    wf = cfg["walk_forward"]
    splits = build_expanding_walk_forward_splits(
        panel, wf["initial_train_days"], wf["view_build_days"],
        wf["test_days"], wf["step_days"], date_col="date"
    )
    actual = panel.pivot(index="date", columns="asset", values=target_col)
    for a in cfg["assets"]:
        if a not in actual.columns: actual[a] = np.nan
    actual = actual[cfg["assets"]]
    actual.index = pd.to_datetime(actual.index)

    # ----- predictions -----
    preds = pd.read_parquet(THIS / cfg["paths"]["all_predictions_out"])
    preds["date"] = pd.to_datetime(preds["date"])
    enabled = {e["name"] for e in cfg["models"] if e.get("include", True)}
    preds = preds[preds["model"].isin(enabled)]
    models = sorted(preds["model"].unique())

    # best BL config per model (from leaderboard)
    lb = pd.read_csv(out_dir / "bl_nrmse_leaderboard.csv")
    lb = lb[lb["model"] != "NoView"].sort_values("mean_sharpe", ascending=False)
    best_cfg_per_model = (lb.drop_duplicates(subset=["model"])[["model", "config"]]
                          .set_index("model")["config"].to_dict())
    print(f"[extras] {len(models)} models, BL champion configs: {best_cfg_per_model}")

    def build_Q_by_fold(model_name):
        sub = preds[preds["model"] == model_name][["fold_id", "date", "asset", "y_pred"]]
        out = {}
        for fid, g in sub.groupby("fold_id"):
            wide = g.pivot_table(index="date", columns="asset", values="y_pred", aggfunc="first")
            for a in cfg["assets"]:
                if a not in wide.columns: wide[a] = np.nan
            wide = wide[cfg["assets"]]
            wide.index = pd.to_datetime(wide.index)
            out[int(fid)] = wide
        return out

    all_rows = []
    for mi, m in enumerate(models):
        t0 = time.time()
        Q_by_fold = build_Q_by_fold(m)
        best_cfg = best_cfg_per_model.get(m, "Main_tau_0.05")
        rows = replay_three_strategies(m, best_cfg, Q_by_fold, actual,
                                         daily_rets, weights_panel, rf_daily,
                                         splits, cfg)
        all_rows.extend(rows)
        print(f"  [{mi+1}/{len(models)}] {m:<14} best_cfg={best_cfg:<22}  ({time.time()-t0:.1f}s)")

    summary = pd.DataFrame(all_rows)
    out_summary = out_dir / "extras_summary.csv"
    summary.to_csv(out_summary, index=False)
    print(f"[extras] wrote {out_summary}  ({len(summary)} rows)")

    # leaderboard: aggregate over folds
    lb = (summary.groupby(["model", "strategy"])
          .agg(mean_sharpe=("sharpe", "mean"),
               sd_sharpe=("sharpe", "std"),
               mean_tr=("total_return", "mean"),
               mean_ann_return=("ann_return", "mean"),
               mean_vol=("vol", "mean"),
               mean_mdd=("mdd", "mean"),
               annual_turnover=("annual_oneway_turnover", "mean"),
               n_folds=("fold_id", "count"))
          .round(4).reset_index())
    out_lb = out_dir / "extras_leaderboard.csv"
    lb.to_csv(out_lb, index=False)
    print(f"[extras] wrote {out_lb}")
    print(f"[extras] total wall: {(time.time()-t0_all)/60:.1f} min")
    print()
    print("=== Extras leaderboard (Sharpe + annual one-way turnover) ===")
    pivot = lb.pivot(index="model", columns="strategy", values="mean_sharpe").round(3)
    print("Mean Sharpe:")
    print(pivot.to_string())
    print()
    pivot_to = lb.pivot(index="model", columns="strategy", values="annual_turnover").round(2)
    print("Annual one-way turnover:")
    print(pivot_to.to_string())


if __name__ == "__main__":
    main()
