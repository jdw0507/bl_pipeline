"""
bl_pipeline/bl_modeling.py
===========================
MAIN SCRIPT 2: Black-Litterman with NRMSE-based dynamic Omega.

Reads config.yaml + outputs/all_predictions.parquet, runs the BL grid
(N models x {Main, Robust} x {tau in taus} + NoView baseline) and writes:
  - outputs/bl_nrmse/bl_nrmse_summary.csv      (one row per (model, config, fold))
  - outputs/bl_nrmse/bl_nrmse_leaderboard.csv  (aggregated over folds)
  - outputs/bl_nrmse/yields_TNX.parquet        (cached ^TNX from yfinance)

Mathematical recap:
  Sigma_t  = 5 * LedoitWolf(daily_returns[t-T:t])              (5d horizon)
  R_m,d    = w_mkt_t . r_d                                     (market return)
  lambda_t = mean(R_m - R_f) / var(R_m)  over T days           (floored at lambda_floor)
  Pi_t     = lambda_t * Sigma_t * w_mkt_t                      (prior)
  P        = I_N                                                 (absolute view)
  Q_t      = ML predicted 5d return                              (from all_predictions)
  NRMSE_i  = sqrt(mean((r-q)^2)) / std(r), over [t-T, t-1]
  Omega_Main_i   = sigma2_i * max(NRMSE_i, eps)^2
  Omega_Robust_i = tau * sigma2_i * max(NRMSE_i, eps)^2

  mu_BL_t  = [(tau Sigma)^-1 + Omega^-1]^-1
             . [(tau Sigma)^-1 Pi + Omega^-1 Q]
  w_t      = argmax mu_BL'w - (lambda/2) w'Sigma w
             s.t. sum(w)=1, w_lo <= w <= w_hi

Usage:
  python bl_modeling.py [--config config.yaml]
"""
from __future__ import annotations
import argparse
import sys
import time
import warnings
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
import yaml
import yfinance as yf
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# package-local imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.data_io import load_dataset, build_asset_panel, build_expanding_walk_forward_splits


# --------------------------------------------------------------------------
# data prep
# --------------------------------------------------------------------------
def load_panels(cfg, project_root: Path):
    ds_path = project_root / cfg["paths"]["dataset_csv"]
    df = pd.read_csv(ds_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True).set_index("Date")
    assets = cfg["assets"]

    close_cols  = [f"Close_{a}" for a in assets]
    weight_cols = [f"MarketCap_Weight_{a}" for a in assets]
    miss = [c for c in close_cols + weight_cols if c not in df.columns]
    if miss:
        raise SystemExit(f"missing columns in dataset: {miss[:5]}...")

    prices  = df[close_cols].copy();  prices.columns  = assets
    weights = df[weight_cols].copy(); weights.columns = assets
    daily_rets = prices.pct_change().dropna(how="all")
    return prices, daily_rets, weights


def load_tnx(cfg, project_root: Path, start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.Series:
    """Load (cache-or-download) ^TNX and convert annual yield % -> per-trading-day rate."""
    cache = project_root / cfg["paths"]["tnx_cache"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    periods = cfg["bl"]["rf_periodicity"]
    if cache.exists():
        s = pd.read_parquet(cache)
        s.index = pd.to_datetime(s.index)
        if s.index.min() <= start_date and s.index.max() >= end_date:
            print(f"[TNX] cached ({s.index.min().date()} -> {s.index.max().date()})")
            return s["rf_daily"]
        print(f"[TNX] cache stale; re-downloading")
    print(f"[TNX] downloading {cfg['bl']['rf_source']} {start_date.date()} -> {end_date.date()}...")
    raw = yf.download(cfg["bl"]["rf_source"],
                       start=start_date - pd.Timedelta(days=10),
                       end=end_date + pd.Timedelta(days=2),
                       progress=False, auto_adjust=False)
    if raw.empty:
        raise SystemExit("[TNX] yfinance returned empty data")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    rf_annual_pct = raw["Close"].astype(float)
    rf_daily = (1.0 + rf_annual_pct / 100.0) ** (1.0 / periods) - 1.0
    out = pd.DataFrame({"rf_annual_pct": rf_annual_pct, "rf_daily": rf_daily})
    out.to_parquet(cache)
    print(f"[TNX] saved {cache} ({len(out)} rows)")
    return out["rf_daily"]


# --------------------------------------------------------------------------
# BL math
# --------------------------------------------------------------------------
def ledoit_wolf_horizon_cov(daily_rets_window: np.ndarray, horizon_days: int) -> np.ndarray:
    """Ledoit-Wolf shrunk DAILY covariance scaled to the prediction horizon
    (x horizon_days, iid assumption) so it matches Q's return scale."""
    lw = LedoitWolf(store_precision=False, assume_centered=False)
    lw.fit(daily_rets_window)
    return lw.covariance_ * float(horizon_days)


def implied_lambda(daily_R_m: np.ndarray, daily_R_f: np.ndarray, floor: float) -> float:
    excess = daily_R_m - daily_R_f
    mu = float(np.mean(excess))
    var = float(np.var(daily_R_m, ddof=1))
    if var <= 1e-12: return floor
    return float(max(mu / var, floor))


def per_asset_nrmse(actual_5d: np.ndarray, pred_5d: np.ndarray) -> np.ndarray:
    err = actual_5d - pred_5d
    rmse  = np.sqrt(np.nanmean(err ** 2, axis=0))
    std_r = np.nanstd(actual_5d, axis=0, ddof=1)
    std_r = np.where(std_r < 1e-8, 1e-8, std_r)
    return rmse / std_r


def bl_posterior(tau: float, sigma: np.ndarray, pi: np.ndarray,
                  omega_diag: np.ndarray, Q: np.ndarray) -> np.ndarray:
    tau_sigma_inv = np.linalg.inv(tau * sigma)
    Omega_inv = np.diag(1.0 / np.maximum(omega_diag, 1e-14))
    A = tau_sigma_inv + Omega_inv
    b = tau_sigma_inv @ pi + Omega_inv @ Q
    return np.linalg.solve(A, b)


def solve_mvo(mu: np.ndarray, sigma: np.ndarray, lam: float, mvo_cfg: dict) -> np.ndarray:
    N = len(mu)
    w_lo = mvo_cfg["weight_lower_bound"]
    w_hi = mvo_cfg["weight_upper_bound"]
    w = cp.Variable(N)
    obj = cp.Maximize(mu @ w - 0.5 * lam * cp.quad_form(w, cp.psd_wrap(sigma)))
    constraints = [cp.sum(w) == 1, w >= w_lo, w <= w_hi]
    prob = cp.Problem(obj, constraints)
    for solver in [mvo_cfg["solver_primary"], *mvo_cfg["solver_fallback"]]:
        try:
            prob.solve(solver=getattr(cp, solver), verbose=False)
            if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
                out = np.maximum(np.asarray(w.value), w_lo)
                s = out.sum()
                return out / s if s > 0 else np.ones(N) / N
        except Exception:
            continue
    return np.ones(N) / N


# --------------------------------------------------------------------------
# backtest loop
# --------------------------------------------------------------------------
def fold_metrics(daily_rets: np.ndarray, daily_rf: np.ndarray) -> dict:
    if len(daily_rets) < 2:
        return dict(sharpe=np.nan, total_return=np.nan, ann_return=np.nan,
                    vol=np.nan, mdd=np.nan, n_days=0)
    excess = daily_rets - daily_rf
    mu = float(np.mean(excess)); sd = float(np.std(daily_rets, ddof=1))
    sharpe = (mu / sd * np.sqrt(252)) if sd > 1e-12 else 0.0   # annualized
    n = len(daily_rets)
    tr = float(np.prod(1.0 + daily_rets) - 1.0)                # period return over the fold (~n trading days)
    ann_return = float((1.0 + tr) ** (252.0 / n) - 1.0)        # annualized (CAGR) return
    vol = sd * np.sqrt(252)                                     # annualized
    cum = np.cumprod(1.0 + daily_rets)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    return dict(sharpe=sharpe, total_return=tr, ann_return=ann_return,
                vol=vol, mdd=mdd, n_days=n)


def run_single_bl(Q_by_fold, actual_by_fold, daily_rets, weights_panel, rf_daily,
                   splits, tau, omega_type, cfg):
    bl = cfg["bl"]
    assets = cfg["assets"]
    T_win = bl["T_win"]; rebal_days = bl["rebal_days"]
    horizon_days = bl["horizon_days"]
    eps = bl["epsilon_nrmse"]; lam_floor = bl["lambda_floor"]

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

        for t in rebal_dates:
            t_pos = all_dates.get_loc(t)
            hold_end_pos = min(t_pos + rebal_days, all_dates.get_loc(test_dates[-1]) + 1)
            hold_dates = all_dates[t_pos:hold_end_pos]
            if len(hold_dates) == 0: continue

            win_start_pos = t_pos - T_win
            if win_start_pos < 0: continue
            win_dates = all_dates[win_start_pos:t_pos]

            R_d = daily_rets.loc[win_dates, assets].values
            if np.isnan(R_d).any():
                R_d = pd.DataFrame(R_d).fillna(0.0).values
            sigma = ledoit_wolf_horizon_cov(R_d, horizon_days)
            sigma2 = np.diag(sigma)

            w_mkt = weights_panel.loc[t, assets].values.astype(float)
            if not np.isclose(w_mkt.sum(), 1.0, atol=1e-6):
                w_mkt = w_mkt / w_mkt.sum() if w_mkt.sum() > 0 else np.ones(len(assets)) / len(assets)

            R_m = R_d @ w_mkt
            R_f = rf_daily.reindex(win_dates).ffill().fillna(0.0).values
            lam = implied_lambda(R_m, R_f, lam_floor)
            pi = lam * sigma @ w_mkt

            if omega_type == "NoView":
                mu_BL = pi
            else:
                if t not in Q_panel.index: continue
                Q = Q_panel.loc[t, assets].values.astype(float)
                if np.isnan(Q).any(): continue

                # NRMSE rolling window — LAGGED by horizon_days so every (Q_s, actual_s)
                # pair is fully observed by decision time t (no look-ahead).
                nrmse_end_pos = t_pos - horizon_days
                nrmse_start_pos = max(0, nrmse_end_pos - T_win)
                nrmse_win_dates = all_dates[nrmse_start_pos:nrmse_end_pos]
                pred_hist = Q_panel.reindex(nrmse_win_dates)[assets].values
                actu_hist = actual_5d_panel.reindex(nrmse_win_dates)[assets].values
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

            w_opt = solve_mvo(mu_BL, sigma, lam, bl["mvo"])
            hold_r = daily_rets.loc[hold_dates, assets].values
            if np.isnan(hold_r).any():
                hold_r = pd.DataFrame(hold_r).fillna(0.0).values
            day_port = hold_r @ w_opt
            day_rf = rf_daily.reindex(hold_dates).ffill().fillna(0.0).values
            port_daily_rets.extend(day_port.tolist())
            port_daily_rf.extend(day_rf.tolist())

        m = fold_metrics(np.array(port_daily_rets), np.array(port_daily_rf))
        m["fold_id"] = fid
        fold_rows.append(m)
    return pd.DataFrame(fold_rows)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def main():
    t_total = time.time()
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Black-Litterman with NRMSE-based Omega.")
    parser.add_argument("--config", type=str, default=str(project_root / "config.yaml"))
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = project_root / cfg["paths"]["bl_outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. data + splits
    print("[INFO] loading dataset...")
    prices, daily_rets, weights_panel = load_panels(cfg, project_root)
    print(f"   prices: {prices.shape}  daily rets: {daily_rets.shape}  weights: {weights_panel.shape}")
    print(f"   date range: {daily_rets.index.min().date()} -> {daily_rets.index.max().date()}")

    rf_daily = load_tnx(cfg, project_root, daily_rets.index.min(), daily_rets.index.max())
    rf_daily = rf_daily.reindex(daily_rets.index).ffill().fillna(0.0)
    print(f"   R_f_daily mean={rf_daily.mean():.6f}  (annual ~{((1+rf_daily.mean())**252-1)*100:.2f}%)")

    target_prefix = cfg["predict"].get("target_prefix", "Return_5d_")
    target_col    = cfg["predict"].get("target_col", "target_5d")
    print(f"[INFO] horizon={cfg['bl']['horizon_days']}d  target={target_col} (prefix {target_prefix})")
    raw = load_dataset(project_root / cfg["paths"]["dataset_csv"], date_col="Date")
    panel = build_asset_panel(raw, date_col="Date", target_prefix=target_prefix,
                               target_name=target_col, include_shared=False,
                               include_close=False, dropna_target=True)
    wf = cfg["walk_forward"]
    splits = build_expanding_walk_forward_splits(
        panel, wf["initial_train_days"], wf["view_build_days"],
        wf["test_days"], wf["step_days"], date_col="date"
    )
    print(f"[INFO] {len(splits)} folds")

    actual_5d = panel.pivot(index="date", columns="asset", values=target_col)[cfg["assets"]]
    actual_5d.index = pd.to_datetime(actual_5d.index)
    actual_by_fold = {int(fid): actual_5d for fid in splits["fold_id"].unique()}

    # 2. predictions
    pred_path = project_root / cfg["paths"]["all_predictions_out"]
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

    # 3. BL grid
    taus = cfg["bl"]["taus"]
    omega_types = cfg["bl"]["omega_types"]
    print(f"\n[INFO] grid: {len(models)} models x {len(omega_types)} omega x {len(taus)} tau = "
          f"{len(models)*len(omega_types)*len(taus)} runs, plus {len(taus) if cfg['bl']['include_noview_baseline'] else 0} NoView")

    all_summary = []
    empty_Q_by_fold = {int(fid): None for fid in splits["fold_id"].unique()}

    if cfg["bl"]["include_noview_baseline"]:
        for t in taus:
            cfg_name = f"NoView_tau_{t['name']}"
            t0 = time.time()
            fold_df = run_single_bl(empty_Q_by_fold, actual_by_fold, daily_rets,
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
                fold_df = run_single_bl(Q_by_fold, actual_by_fold, daily_rets,
                                         weights_panel, rf_daily, splits,
                                         t["value"], omega_type, cfg)
                fold_df["model"] = model_name; fold_df["config"] = cfg_name
                all_summary.append(fold_df)
            print(f"  [{mi+1:>2}/{len(models)}] {model_name:<32} omega={omega_type:<6}  ({time.time()-t_om:.1f}s)")

    # 4. write outputs
    summary = pd.concat(all_summary, ignore_index=True)[
        ["model", "config", "fold_id", "sharpe", "total_return", "ann_return", "vol", "mdd", "n_days"]
    ]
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
    print("BL-NRMSE Leaderboard (top 20 by mean Sharpe across folds)")
    print("=" * 100)
    print(leader.head(20).to_string(index=False))
    print(f"\n[INFO] total wall time: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
