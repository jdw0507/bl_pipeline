"""
make_equity_curves.py
=====================
Reconstruct daily portfolio equity curves (start = 100) for:
  - Benchmark: 22-asset equal-weight buy & hold
  - Top-3 BL strategies (by mean Sharpe in the leaderboard, distinct models)

across ALL folds (concatenated chronologically). Writes
  outputs/bl_nrmse_<h>/equity_curves.csv

make_report.py picks this up and renders the time-series chart.

Usage:
  python make_equity_curves.py --horizon 21d
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
from lib.data_io import load_dataset, build_asset_panel, build_expanding_walk_forward_splits
import bl_modeling as blm

HORIZON_CFG = {"1d": "config_1d.yaml", "5d": "config.yaml",
               "21d": "config_21d.yaml", "63d": "config_63d.yaml",
               "63dlong": "config_63dlong.yaml",
               "5d_basic7": "config_5d_basic7.yaml", "21d_basic7": "config_21d_basic7.yaml",
               "63d_basic7": "config_63d_basic7.yaml", "63dlong_basic7": "config_63dlong_basic7.yaml",
               "5d_hpo": "config_5d_hpo.yaml", "21d_hpo": "config_21d_hpo.yaml",
               "63d_hpo": "config_63d_hpo.yaml", "63dlong_hpo": "config_63dlong_hpo.yaml",
               # Time-varying universe variants (DJ30 / SP500, 22-asset-matched walk-forward)
               "63d_hpo_dj30":  "config_63d_hpo_dj30_match22.yaml",
               "63d_hpo_sp500": "config_63d_hpo_sp500_match22.yaml"}


def parse_config_label(full_cfg: str):
    """'Robust_tau_0.05' -> ('Robust', 0.05);  'Main_tau_1_over_T' -> ('Main', 1/252)."""
    if full_cfg.startswith("Robust"):
        return "Robust", 0.05  # tau-invariant; any value
    if full_cfg.startswith("Main_tau_1_over_T"):
        return "Main", 1.0 / 252
    if full_cfg.startswith("Main_tau_0.025"):
        return "Main", 0.025
    if full_cfg.startswith("Main_tau_0.05"):
        return "Main", 0.05
    return "Main", 0.05


def replay_strategy_daily(Q_by_fold, actual_by_fold, daily_rets, weights_panel, rf_daily,
                           splits, tau, omega_type, cfg):
    """Replay BL backtest for one (tau, omega_type), returning a daily portfolio-
    return Series concatenated across all folds. Time-varying universe aware:
    at each rebalance date only the active subset (non-NaN weight + non-NaN view)
    is solved and weighted; inactive members get 0 weight.
    """
    bl = cfg["bl"]; assets = cfg["assets"]
    T_win = bl["T_win"]; rebal_days = bl["rebal_days"]; horizon_days = bl["horizon_days"]
    eps = bl["epsilon_nrmse"]; lam_floor = bl["lambda_floor"]
    min_active = cfg.get("universe", {}).get("min_active_assets", 5)
    all_dates = daily_rets.index
    out_dates, out_rets = [], []

    for sr in splits.itertuples(index=False):
        fid = int(sr.fold_id)
        Q_panel = Q_by_fold.get(fid)
        if Q_panel is None and omega_type != "NoView":
            continue
        actual_panel = actual_by_fold.get(fid)
        ts0, ts1 = pd.Timestamp(sr.test_start), pd.Timestamp(sr.test_end)
        test_dates = all_dates[(all_dates >= ts0) & (all_dates <= ts1)]
        if len(test_dates) == 0:
            continue
        rebal_dates = test_dates[list(range(0, len(test_dates), rebal_days))]

        for t in rebal_dates:
            t_pos = all_dates.get_loc(t)
            hold_end = min(t_pos + rebal_days, all_dates.get_loc(test_dates[-1]) + 1)
            hold_dates = all_dates[t_pos:hold_end]
            if len(hold_dates) == 0:
                continue
            win_start = t_pos - T_win
            if win_start < 0:
                continue
            win_dates = all_dates[win_start:t_pos]

            # ---- active subset ----
            w_mkt_full = weights_panel.loc[t, assets].values.astype(float)
            active = ~np.isnan(w_mkt_full) & (w_mkt_full > 0)
            if omega_type != "NoView":
                if t not in Q_panel.index: continue
                Q_full = Q_panel.loc[t, assets].values.astype(float)
                active = active & ~np.isnan(Q_full)
            if active.sum() < min_active: continue
            active_idx = np.where(active)[0]
            n_a = len(active_idx)

            # ---- Σ on active subset (NaN returns -> 0) ----
            R_d_full = daily_rets.loc[win_dates, assets].values
            R_d_full = np.where(np.isnan(R_d_full), 0.0, R_d_full)
            R_d = R_d_full[:, active_idx]
            sigma = blm.ledoit_wolf_horizon_cov(R_d, horizon_days)
            sigma2 = np.diag(sigma)

            # ---- w_mkt active + renormalised ----
            w_mkt = w_mkt_full[active_idx]
            s_w = w_mkt.sum()
            w_mkt = w_mkt / s_w if s_w > 0 else np.ones(n_a) / n_a

            R_m = R_d @ w_mkt
            R_f = rf_daily.reindex(win_dates).ffill().fillna(0.0).values
            lam = blm.implied_lambda(R_m, R_f, lam_floor)
            pi = lam * sigma @ w_mkt

            if omega_type == "NoView":
                mu_BL = pi
            else:
                Q = Q_full[active_idx]
                # NRMSE LAGGED by horizon_days (no look-ahead)
                nrmse_end_pos = t_pos - horizon_days
                nrmse_start_pos = max(0, nrmse_end_pos - T_win)
                nrmse_win_dates = all_dates[nrmse_start_pos:nrmse_end_pos]
                pred_hist = Q_panel.reindex(nrmse_win_dates)[assets].values[:, active_idx]
                actu_hist = actual_panel.reindex(nrmse_win_dates)[assets].values[:, active_idx]
                mask = np.isnan(pred_hist) | np.isnan(actu_hist)
                pred_hist = np.where(mask, np.nan, pred_hist)
                actu_hist = np.where(mask, np.nan, actu_hist)
                n_valid = (~mask).sum(axis=0)
                nrmse = np.where(n_valid >= 5, blm.per_asset_nrmse(actu_hist, pred_hist), 1.0)
                nrmse_eff = np.maximum(nrmse, eps)
                omega_diag = (tau * sigma2 * nrmse_eff**2) if omega_type == "Robust" else (sigma2 * nrmse_eff**2)
                mu_BL = blm.bl_posterior(tau, sigma, pi, omega_diag, Q)

            # ---- MVO on active, pad to full ----
            w_opt_a = blm.solve_mvo(mu_BL, sigma, lam, bl["mvo"])
            w_opt = np.zeros(len(assets))
            w_opt[active_idx] = w_opt_a
            # ---- daily P&L (NaN returns -> 0 so inactive contribute 0 via zero weight) ----
            hold_r = daily_rets.loc[hold_dates, assets].values
            hold_r = np.where(np.isnan(hold_r), 0.0, hold_r)
            day_port = hold_r @ w_opt
            for d, rr in zip(hold_dates, day_port):
                out_dates.append(d); out_rets.append(float(rr))

    s = pd.Series(out_rets, index=pd.DatetimeIndex(out_dates)).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    return s


def benchmark_buy_hold(daily_rets, weights_panel, assets, test_dates):
    """Equal-weight buy & hold over the *active* universe at each date.

    For time-varying universes (DJ30/SP500), "active" = members with non-NaN
    market-cap weight at the date. Weights drift between rebalances; whenever
    a new member enters or an existing member exits, weights are re-equalised
    across the newly active set. For fixed universes this reduces to the
    classic 1/N drift portfolio.
    """
    rets = daily_rets.loc[test_dates, assets]
    # Active mask = weights_panel non-NaN at each date (TV); for fixed universe = all True
    active_mat = ~weights_panel.loc[test_dates, assets].isna()
    out = []
    prev_active = None
    w = None
    for d in test_dates:
        active = active_mat.loc[d].values
        # re-equalise when active set changes (or first iteration)
        if prev_active is None or not np.array_equal(active, prev_active):
            n = int(active.sum())
            w = np.where(active, 1.0 / max(n, 1), 0.0)
            prev_active = active.copy()
        r = np.where(np.isnan(rets.loc[d].values), 0.0, rets.loc[d].values)
        port_r = float(np.dot(w, r))
        out.append(port_r)
        # drift only the active weights
        w = w * (1.0 + r)
        s = w.sum()
        w = w / s if s > 0 else np.where(active, 1.0 / max(active.sum(), 1), 0.0)
    return pd.Series(out, index=test_dates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", choices=list(HORIZON_CFG), default="21d")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(THIS / HORIZON_CFG[args.horizon], "r", encoding="utf-8"))

    # data
    prices, daily_rets, weights_panel = blm.load_panels(cfg, THIS)
    rf_daily = blm.load_tnx(cfg, THIS, daily_rets.index.min(), daily_rets.index.max())
    rf_daily = rf_daily.reindex(daily_rets.index).ffill().fillna(0.0)
    target_prefix = cfg["predict"].get("target_prefix", "Return_5d_")
    target_col = cfg["predict"].get("target_col", "target_5d")
    raw = load_dataset(THIS / cfg["paths"]["dataset_csv"], date_col="Date")
    panel = build_asset_panel(raw, date_col="Date", target_prefix=target_prefix,
                               target_name=target_col, include_shared=False,
                               include_close=False, dropna_target=True)
    wf = cfg["walk_forward"]
    splits = build_expanding_walk_forward_splits(panel, wf["initial_train_days"],
                wf["view_build_days"], wf["test_days"], wf["step_days"], date_col="date")
    actual = panel.pivot(index="date", columns="asset", values=target_col)
    # add NaN columns for cfg assets absent from panel (delisted TV-universe tickers)
    for a in cfg["assets"]:
        if a not in actual.columns: actual[a] = np.nan
    actual = actual[cfg["assets"]]
    actual.index = pd.to_datetime(actual.index)
    actual_by_fold = {int(f): actual for f in splits["fold_id"].unique()}

    # predictions
    pred_path = THIS / cfg["paths"]["all_predictions_out"]
    preds = pd.read_parquet(pred_path); preds["date"] = pd.to_datetime(preds["date"])

    # top-k strategies (distinct models) from leaderboard
    lb = pd.read_csv(THIS / cfg["paths"]["bl_outputs_dir"] / "bl_nrmse_leaderboard.csv")
    lb = lb[lb["model"] != "NoView"].sort_values("mean_sharpe", ascending=False)
    top = lb.drop_duplicates(subset=["model"]).head(args.topk)
    strategies = [(r.model, r.config, float(r.mean_sharpe)) for r in top.itertuples()]
    print(f"[equity] horizon={args.horizon}  top-{args.topk}:")
    for m, c, s in strategies:
        print(f"   {m:30} {c:20} Sharpe {s:.3f}")

    def build_Q_by_fold(model_name):
        sub = preds[preds["model"] == model_name][["fold_id", "date", "asset", "y_pred"]]
        out = {}
        for fid, g in sub.groupby("fold_id"):
            wide = g.pivot_table(index="date", columns="asset", values="y_pred", aggfunc="first")
            for a in cfg["assets"]:
                if a not in wide.columns: wide[a] = np.nan
            wide = wide[cfg["assets"]]; wide.index = pd.to_datetime(wide.index)
            out[int(fid)] = wide
        return out

    # all test dates (union across folds)
    test_dates = []
    for sr in splits.itertuples(index=False):
        td = daily_rets.index[(daily_rets.index >= pd.Timestamp(sr.test_start)) &
                               (daily_rets.index <= pd.Timestamp(sr.test_end))]
        test_dates.extend(td.tolist())
    test_dates = pd.DatetimeIndex(sorted(set(test_dates)))

    # benchmark
    bench_r = benchmark_buy_hold(daily_rets, weights_panel, cfg["assets"], test_dates)
    curves = {"Benchmark_EW_BuyHold": (1.0 + bench_r).cumprod() * 100.0}

    # strategies
    for m, c, s in strategies:
        omega_type, tau = parse_config_label(c)
        Q_by_fold = build_Q_by_fold(m)
        sr = replay_strategy_daily(Q_by_fold, actual_by_fold, daily_rets, weights_panel,
                                    rf_daily, splits, tau, omega_type, cfg)
        sr = sr.reindex(test_dates).fillna(0.0)
        label = f"{m}|{omega_type}"
        curves[label] = (1.0 + sr).cumprod() * 100.0

    eq = pd.DataFrame(curves)
    eq.index.name = "date"
    # fold boundaries (test_start of each fold) for the chart
    fold_bounds = [pd.Timestamp(sr.test_start) for sr in splits.itertuples(index=False)]
    out_dir = THIS / cfg["paths"]["bl_outputs_dir"]
    eq.to_csv(out_dir / "equity_curves.csv")
    pd.Series(fold_bounds).to_csv(out_dir / "fold_bounds.csv", index=False, header=["test_start"])
    print(f"[equity] wrote {out_dir/'equity_curves.csv'}  ({len(eq)} days, {eq.shape[1]} series)")
    print(eq.iloc[[-1]].round(1).to_string())


if __name__ == "__main__":
    main()
