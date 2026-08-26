"""
make_interactive.py
===================
Build a self-contained interactive HTML (vanilla JS canvas, no external libs)
for a given horizon:

  - line chart of cumulative portfolio value (start=100) for the equal-weight
    buy&hold benchmark + top-3 BL strategies, across all folds
  - thin vertical lines at rebalance/prediction dates (for the selected strategy)
  - click any date -> detail panel showing, for the selected strategy:
      * portfolio value, cumulative return (vs start), cumulative annualized Sharpe
      * portfolio weights in effect on that date
      * if a rebalance date: per-asset predicted return (Q), actual realized
        horizon return, error, plus cross-sectional sign-accuracy and rank-IC

Usage:
  python make_interactive.py --horizon 21d
Output:
  outputs/interactive_<h>.html
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
from lib.data_io import load_dataset, build_asset_panel, build_expanding_walk_forward_splits
import bl_modeling as blm

HORIZON_CFG = {"1d": ("config_1d.yaml", "1일"), "5d": ("config.yaml", "5일"),
               "21d": ("config_21d.yaml", "21일"), "63d": ("config_63d.yaml", "63일"),
               "63dlong": ("config_63dlong.yaml", "63일(장기 26-fold)"),
               "5d_basic7": ("config_5d_basic7.yaml", "5일 (basic 7)"),
               "21d_basic7": ("config_21d_basic7.yaml", "21일 (basic 7)"),
               "63d_basic7": ("config_63d_basic7.yaml", "63일 (basic 7)"),
               "63dlong_basic7": ("config_63dlong_basic7.yaml", "63일 장기 (basic 7)"),
               "5d_hpo": ("config_5d_hpo.yaml", "5일 (HPO 7-model)"),
               "21d_hpo": ("config_21d_hpo.yaml", "21일 (HPO 7-model)"),
               "63d_hpo": ("config_63d_hpo.yaml", "63일 (HPO 7-model)"),
               "63dlong_hpo": ("config_63dlong_hpo.yaml", "63일 장기 (HPO 7-model)")}


def parse_config_label(full_cfg: str):
    if full_cfg.startswith("Robust"): return "Robust", 0.05
    if full_cfg.startswith("Main_tau_1_over_T"): return "Main", 1.0 / 252
    if full_cfg.startswith("Main_tau_0.025"): return "Main", 0.025
    if full_cfg.startswith("Main_tau_0.05"): return "Main", 0.05
    return "Main", 0.05


def replay_rich(Q_by_fold, actual_by_fold, daily_rets, weights_panel, rf_daily,
                 splits, tau, omega_type, cfg):
    """Return (daily_ret Series indexed by date, rebals dict{date->event})."""
    bl = cfg["bl"]; assets = cfg["assets"]
    T_win = bl["T_win"]; rebal_days = bl["rebal_days"]; horizon_days = bl["horizon_days"]
    eps = bl["epsilon_nrmse"]; lam_floor = bl["lambda_floor"]
    all_dates = daily_rets.index
    out_dates, out_rets = [], []
    rebals = {}

    for sr in splits.itertuples(index=False):
        fid = int(sr.fold_id)
        Q_panel = Q_by_fold.get(fid)
        if Q_panel is None: continue
        actual_panel = actual_by_fold.get(fid)
        ts0, ts1 = pd.Timestamp(sr.test_start), pd.Timestamp(sr.test_end)
        test_dates = all_dates[(all_dates >= ts0) & (all_dates <= ts1)]
        if len(test_dates) == 0: continue
        rebal_dates = test_dates[list(range(0, len(test_dates), rebal_days))]

        for t in rebal_dates:
            t_pos = all_dates.get_loc(t)
            hold_end = min(t_pos + rebal_days, all_dates.get_loc(test_dates[-1]) + 1)
            hold_dates = all_dates[t_pos:hold_end]
            if len(hold_dates) == 0: continue
            win_start = t_pos - T_win
            if win_start < 0: continue
            win_dates = all_dates[win_start:t_pos]

            R_d = daily_rets.loc[win_dates, assets].values
            if np.isnan(R_d).any(): R_d = pd.DataFrame(R_d).fillna(0.0).values
            sigma = blm.ledoit_wolf_horizon_cov(R_d, horizon_days)
            sigma2 = np.diag(sigma)
            w_mkt = weights_panel.loc[t, assets].values.astype(float)
            if not np.isclose(w_mkt.sum(), 1.0, atol=1e-6):
                w_mkt = w_mkt / w_mkt.sum() if w_mkt.sum() > 0 else np.ones(len(assets)) / len(assets)
            R_m = R_d @ w_mkt
            R_f = rf_daily.reindex(win_dates).ffill().fillna(0.0).values
            lam = blm.implied_lambda(R_m, R_f, lam_floor)
            pi = lam * sigma @ w_mkt
            if t not in Q_panel.index: continue
            Q = Q_panel.loc[t, assets].values.astype(float)
            if np.isnan(Q).any(): continue
            # NRMSE rolling window LAGGED by horizon_days (no look-ahead)
            nrmse_end_pos = t_pos - horizon_days
            nrmse_start_pos = max(0, nrmse_end_pos - T_win)
            nrmse_win_dates = all_dates[nrmse_start_pos:nrmse_end_pos]
            pred_hist = Q_panel.reindex(nrmse_win_dates)[assets].values
            actu_hist = actual_panel.reindex(nrmse_win_dates)[assets].values
            mask = np.isnan(pred_hist) | np.isnan(actu_hist)
            pred_hist = np.where(mask, np.nan, pred_hist); actu_hist = np.where(mask, np.nan, actu_hist)
            n_valid = (~mask).sum(axis=0)
            nrmse = np.where(n_valid >= 5, blm.per_asset_nrmse(actu_hist, pred_hist), 1.0)
            nrmse_eff = np.maximum(nrmse, eps)
            omega_diag = (tau * sigma2 * nrmse_eff**2) if omega_type == "Robust" else (sigma2 * nrmse_eff**2)
            mu_BL = blm.bl_posterior(tau, sigma, pi, omega_diag, Q)
            w_opt = blm.solve_mvo(mu_BL, sigma, lam, bl["mvo"])

            # realized horizon return per asset (the target at date t)
            y_true = actual_panel.loc[t, assets].values.astype(float) if t in actual_panel.index else np.full(len(assets), np.nan)
            valid = ~np.isnan(y_true)
            if valid.sum() >= 3:
                sign_acc = float(np.mean(np.sign(Q[valid]) == np.sign(y_true[valid])))
                try:
                    ic = float(spearmanr(Q[valid], y_true[valid]).correlation)
                except Exception:
                    ic = float("nan")
            else:
                sign_acc, ic = float("nan"), float("nan")

            rebals[t.strftime("%Y-%m-%d")] = {
                "weights": {assets[i]: round(float(w_opt[i]), 4) for i in range(len(assets)) if w_opt[i] > 1e-4},
                "pred":   {assets[i]: round(float(Q[i]), 4) for i in range(len(assets))},
                "actual": {assets[i]: (round(float(y_true[i]), 4) if not np.isnan(y_true[i]) else None) for i in range(len(assets))},
                "sign_acc": None if np.isnan(sign_acc) else round(sign_acc, 3),
                "ic": None if np.isnan(ic) else round(ic, 3),
                # BL inputs/outputs for the rebalance equation
                "tau": float(tau),
                "lambda": round(float(lam), 4),
                "omega_type": omega_type,
                "w_mkt": {assets[i]: round(float(w_mkt[i]), 4) for i in range(len(assets))},
                "sigma2": {assets[i]: round(float(sigma2[i]), 6) for i in range(len(assets))},
                "nrmse":  {assets[i]: round(float(nrmse_eff[i]), 4) for i in range(len(assets))},
                "pi":     {assets[i]: round(float(pi[i]), 5) for i in range(len(assets))},
                "omega":  {assets[i]: round(float(omega_diag[i]), 8) for i in range(len(assets))},
                "mu_BL":  {assets[i]: round(float(mu_BL[i]), 5) for i in range(len(assets))},
            }

            hold_r = daily_rets.loc[hold_dates, assets].values
            if np.isnan(hold_r).any(): hold_r = pd.DataFrame(hold_r).fillna(0.0).values
            day_port = hold_r @ w_opt
            for d, rr in zip(hold_dates, day_port):
                out_dates.append(d); out_rets.append(float(rr))

    s = pd.Series(out_rets, index=pd.DatetimeIndex(out_dates)).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    return s, rebals


def benchmark_buy_hold(daily_rets, assets, test_dates):
    rets = daily_rets.loc[test_dates, assets].fillna(0.0)
    N = len(assets); w = np.ones(N) / N; out = []
    for d in test_dates:
        r = rets.loc[d].values
        out.append(float(np.dot(w, r)))
        w = w * (1.0 + r); s = w.sum(); w = w / s if s > 0 else np.ones(N) / N
    return pd.Series(out, index=test_dates)


def cum_series(daily_ret: pd.Series, rf_daily: pd.Series):
    """value(start 100), cum_ret, cum annualized Sharpe arrays aligned to daily_ret.index."""
    r = daily_ret.values
    val = 100.0 * np.cumprod(1.0 + r)
    cum_ret = val / 100.0 - 1.0
    rf = rf_daily.reindex(daily_ret.index).ffill().fillna(0.0).values
    ex = r - rf
    cum_sharpe = np.full(len(r), np.nan)
    for i in range(len(r)):
        if i >= 1:
            sd = np.std(r[:i+1], ddof=1)
            cum_sharpe[i] = (np.mean(ex[:i+1]) / sd * np.sqrt(252)) if sd > 1e-12 else 0.0
    return val, cum_ret, cum_sharpe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", choices=list(HORIZON_CFG), default="21d")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()
    cfg_name, horizon_label = HORIZON_CFG[args.horizon]
    cfg = yaml.safe_load(open(THIS / cfg_name, "r", encoding="utf-8"))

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
    actual = panel.pivot(index="date", columns="asset", values=target_col)[cfg["assets"]]
    actual.index = pd.to_datetime(actual.index)
    actual_by_fold = {int(f): actual for f in splits["fold_id"].unique()}

    preds = pd.read_parquet(THIS / cfg["paths"]["all_predictions_out"])
    preds["date"] = pd.to_datetime(preds["date"])
    lb = pd.read_csv(THIS / cfg["paths"]["bl_outputs_dir"] / "bl_nrmse_leaderboard.csv")
    lb = lb[lb["model"] != "NoView"].sort_values("mean_sharpe", ascending=False)
    top = lb.drop_duplicates(subset=["model"]).head(args.topk)
    strategies = [(r.model, r.config) for r in top.itertuples()]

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

    test_dates = []
    for sr in splits.itertuples(index=False):
        td = daily_rets.index[(daily_rets.index >= pd.Timestamp(sr.test_start)) &
                               (daily_rets.index <= pd.Timestamp(sr.test_end))]
        test_dates.extend(td.tolist())
    test_dates = pd.DatetimeIndex(sorted(set(test_dates)))
    date_strs = [d.strftime("%Y-%m-%d") for d in test_dates]
    didx = {d: i for i, d in enumerate(date_strs)}

    series = {}
    # benchmark
    bench_r = benchmark_buy_hold(daily_rets, cfg["assets"], test_dates)
    bv, bcr, bsh = cum_series(bench_r, rf_daily)
    series["벤치마크 (동일비중 Buy&Hold)"] = {
        "is_strategy": False,
        "value": [round(x, 2) for x in bv],
        "cum_ret": [round(x, 4) for x in bcr],
        "cum_sharpe": [None if np.isnan(x) else round(x, 3) for x in bsh],
        "rebal_idx": [], "rebals": {},
    }
    order = ["벤치마크 (동일비중 Buy&Hold)"]

    for rank, (m, c) in enumerate(strategies, start=1):
        omega_type, tau = parse_config_label(c)
        Q_by_fold = build_Q_by_fold(m)
        sr_ret, rebals = replay_rich(Q_by_fold, actual_by_fold, daily_rets, weights_panel,
                                      rf_daily, splits, tau, omega_type, cfg)
        sr_ret = sr_ret.reindex(test_dates).fillna(0.0)
        v, cr, sh = cum_series(sr_ret, rf_daily)
        rebal_idx = sorted(didx[d] for d in rebals if d in didx)
        rebals_byidx = {str(didx[d]): rebals[d] for d in rebals if d in didx}
        name = f"{rank}위  {m}  ·  {omega_type}"
        series[name] = {
            "is_strategy": True,
            "value": [round(x, 2) for x in v],
            "cum_ret": [round(x, 4) for x in cr],
            "cum_sharpe": [None if np.isnan(x) else round(x, 3) for x in sh],
            "rebal_idx": rebal_idx,
            "rebals": rebals_byidx,
        }
        order.append(name)

    fold_bounds_idx = []
    for sr in splits.itertuples(index=False):
        ds = pd.Timestamp(sr.test_start).strftime("%Y-%m-%d")
        if ds in didx: fold_bounds_idx.append(didx[ds])

    data = {
        "horizon": horizon_label, "dates": date_strs, "order": order,
        "series": series, "assets": cfg["assets"], "fold_bounds": fold_bounds_idx,
        "horizon_days": cfg["bl"]["horizon_days"],
    }

    html = HTML_TEMPLATE.replace("/*DATA*/", json.dumps(data, ensure_ascii=False))
    out = THIS / "outputs" / f"interactive_{args.horizon}.html"
    out.write_text(html, encoding="utf-8")
    print(f"[interactive] wrote {out}  ({out.stat().st_size/1e3:.0f} KB)  "
          f"{len(date_strs)} days, {len(strategies)} strategies")


HTML_TEMPLATE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<title>Interactive BL Portfolio</title>
<style>
 body{font-family:'Malgun Gothic',-apple-system,sans-serif;margin:0;padding:18px;color:#222;background:#fafbfc}
 h1{font-size:21px;color:#2a3f5f;margin:0 0 4px}
 .sub{color:#666;font-size:13px;margin-bottom:12px}
 .wrap{display:grid;grid-template-columns:1fr 380px;gap:16px;align-items:start}
 .card{background:#fff;border:1px solid #e6e9ef;border-radius:8px;padding:14px}
 canvas{width:100%;height:440px;display:block;cursor:crosshair}
 select{font-size:14px;padding:5px 8px;border-radius:5px;border:1px solid #ccc}
 .legend{font-size:12px;margin-top:8px}
 .legend span{display:inline-block;margin-right:14px}
 .sw{display:inline-block;width:12px;height:3px;vertical-align:middle;margin-right:5px}
 .kpi{display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 12px}
 .kpi div{background:#f4f7fb;border-radius:6px;padding:8px 12px;font-size:12px;flex:1;min-width:90px}
 .kpi b{display:block;font-size:17px;color:#2a3f5f;margin-top:2px}
 table{border-collapse:collapse;width:100%;font-size:12px;margin-top:8px}
 th,td{border:1px solid #eee;padding:3px 6px;text-align:right}
 th{background:#2a3f5f;color:#fff;position:sticky;top:0}
 td:first-child,th:first-child{text-align:left}
 .pos{color:#1a7f37}.neg{color:#c4322b}
 .reb{background:#fff7e6;border-left:4px solid #e8a33d;padding:6px 10px;border-radius:5px;font-size:12px;margin:8px 0}
 .formula{background:#f0f4fb;border-left:4px solid #4C72B0;padding:8px 11px;border-radius:5px;font-size:12px;margin:6px 0;line-height:1.55}
 .formula div{margin:2px 0}
 .bar{height:10px;background:#4C72B0;border-radius:2px;display:inline-block}
 .muted{color:#999;font-size:12px}
 h3{font-size:14px;margin:14px 0 4px;color:#2a3f5f}
</style></head><body>
<h1>인터랙티브 포트폴리오 — <span id="hz"></span> horizon</h1>
<div class="sub">그래프의 아무 날짜나 클릭하세요. 전략 선택은 우측 상단 드롭다운. 얇은 세로선 = 예측·리밸런싱 발생일(선택 전략 기준), 굵은 회색선 = fold 경계.</div>
<div class="wrap">
 <div class="card">
   <div style="display:flex;justify-content:space-between;align-items:center">
     <div><b>누적 포트폴리오 가격</b> <span class="muted">(시작=100, 전체 fold 연속)</span></div>
     <select id="sel"></select>
   </div>
   <canvas id="cv"></canvas>
   <div class="legend" id="lg"></div>
 </div>
 <div class="card" id="panel"></div>
</div>
<script>
const D = /*DATA*/;
document.getElementById('hz').textContent = D.horizon;
const COLORS = ['#000000','#C44E52','#55A868','#4C72B0','#8172B3'];
const names = D.order;
const sel = document.getElementById('sel');
names.forEach((n,i)=>{ if(D.series[n].is_strategy){ const o=document.createElement('option'); o.value=n; o.textContent=n; sel.appendChild(o);} });
let selName = sel.value;
let selIdx = D.dates.length-1;

const cv = document.getElementById('cv'); const ctx = cv.getContext('2d');
function resize(){ const r=cv.getBoundingClientRect(); cv.width=r.width*devicePixelRatio; cv.height=440*devicePixelRatio; ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0); draw(); }
window.addEventListener('resize',resize);

const PAD={l:48,r:14,t:14,b:34};
function plotDims(){ const w=cv.width/devicePixelRatio, h=cv.height/devicePixelRatio; return {w,h,pw:w-PAD.l-PAD.r,ph:h-PAD.t-PAD.b}; }
let LOG=false;
function yRange(){ let mn=1e9,mx=-1e9; names.forEach(n=>{D.series[n].value.forEach(v=>{if(v<mn)mn=v;if(v>mx)mx=v;});}); LOG = (mx/Math.max(mn,1e-9) > 50); if(LOG){return [Math.max(mn*0.9,1e-6), mx*1.1];} const pad=(mx-mn)*0.05; return [Math.max(0,mn-pad),mx+pad]; }
function xToPx(i){const {pw}=plotDims();return PAD.l + pw*i/(D.dates.length-1);}
function yToPx(v){const {ph}=plotDims();const [mn,mx]=YR;if(LOG){const lo=Math.log10(mn),hi=Math.log10(mx);return PAD.t+ph*(1-(Math.log10(Math.max(v,1e-9))-lo)/(hi-lo));}return PAD.t+ph*(1-(v-mn)/(mx-mn));}
let YR=[0,1];

function draw(){
  YR=yRange(); const {w,h,pw,ph}=plotDims();
  ctx.clearRect(0,0,w,h);
  // grid + y labels
  ctx.strokeStyle='#eee'; ctx.fillStyle='#888'; ctx.font='11px sans-serif'; ctx.textAlign='right';
  if(LOG){const lo=Math.log10(YR[0]),hi=Math.log10(YR[1]);for(let k=Math.ceil(lo);k<=Math.floor(hi);k++){const v=Math.pow(10,k);const y=yToPx(v);ctx.beginPath();ctx.moveTo(PAD.l,y);ctx.lineTo(w-PAD.r,y);ctx.stroke();ctx.fillText(v>=1000?(v/1000)+'k':v.toFixed(0),PAD.l-5,y+3);}}
  else{for(let k=0;k<=4;k++){const v=YR[0]+(YR[1]-YR[0])*k/4;const y=yToPx(v);ctx.beginPath();ctx.moveTo(PAD.l,y);ctx.lineTo(w-PAD.r,y);ctx.stroke();ctx.fillText(v.toFixed(0),PAD.l-5,y+3);}}
  // fold boundaries
  ctx.strokeStyle='#bbb'; ctx.setLineDash([2,2]); ctx.fillStyle='#999'; ctx.textAlign='left';
  D.fold_bounds.forEach((idx,k)=>{const x=xToPx(idx);ctx.beginPath();ctx.moveTo(x,PAD.t);ctx.lineTo(x,h-PAD.b);ctx.stroke();ctx.fillText('Fold '+k,x+2,PAD.t+10);});
  ctx.setLineDash([]);
  // rebalance ticks for selected strategy
  const ss=D.series[selName];
  if(ss){ctx.strokeStyle='rgba(232,163,61,0.45)';ss.rebal_idx.forEach(idx=>{const x=xToPx(idx);ctx.beginPath();ctx.moveTo(x,PAD.t);ctx.lineTo(x,h-PAD.b);ctx.stroke();});}
  // lines
  names.forEach((n,ni)=>{const s=D.series[n];ctx.strokeStyle=COLORS[ni%COLORS.length];ctx.lineWidth=(n===selName)?2.4:1.3;if(!n.includes('벤치')&&n!==selName)ctx.globalAlpha=0.5;ctx.beginPath();s.value.forEach((v,i)=>{const x=xToPx(i),y=yToPx(v);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();ctx.globalAlpha=1;});
  // baseline 100
  ctx.strokeStyle='#ccc';ctx.setLineDash([4,3]);const y100=yToPx(100);ctx.beginPath();ctx.moveTo(PAD.l,y100);ctx.lineTo(w-PAD.r,y100);ctx.stroke();ctx.setLineDash([]);
  // selected date marker
  const xs=xToPx(selIdx);ctx.strokeStyle='#444';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(xs,PAD.t);ctx.lineTo(xs,h-PAD.b);ctx.stroke();
  const sv=D.series[selName].value[selIdx];ctx.fillStyle='#444';ctx.beginPath();ctx.arc(xs,yToPx(sv),3.5,0,7);ctx.fill();
  // x labels (first, fold bounds, last)
  ctx.fillStyle='#888';ctx.textAlign='center';ctx.font='10px sans-serif';
  const ticks=[0,...D.fold_bounds,D.dates.length-1];
  [...new Set(ticks)].forEach(i=>{ctx.fillText(D.dates[i].slice(2),xToPx(i),h-PAD.b+14);});
}

function legend(){const lg=document.getElementById('lg');lg.innerHTML=names.map((n,i)=>`<span><span class="sw" style="background:${COLORS[i%COLORS.length]}"></span>${n}</span>`).join('')+`<span><span class="sw" style="background:rgba(232,163,61,0.7)"></span>리밸런싱일</span>`;}

function fmtPct(x){return (x>=0?'+':'')+(x*100).toFixed(2)+'%';}
function panel(){
  const p=document.getElementById('panel');const s=D.series[selName];const i=selIdx;const d=D.dates[i];
  const cs=s.cum_sharpe[i];
  let html=`<div style="font-size:13px;color:#666">${selName}</div>`;
  html+=`<h3>${d}</h3>`;
  html+=`<div class="kpi"><div>포트폴리오 가치<b>${s.value[i].toFixed(1)}</b></div>`+
        `<div>누적수익(시작대비)<b class="${s.cum_ret[i]>=0?'pos':'neg'}">${fmtPct(s.cum_ret[i])}</b></div>`+
        `<div>누적 Sharpe(연율)<b>${cs==null?'—':cs.toFixed(2)}</b></div></div>`;
  // find rebalance in effect (<= i)
  const reb=s.rebals; const ridxs=s.rebal_idx.filter(x=>x<=i); const lastReb=ridxs.length?ridxs[ridxs.length-1]:null;
  const isRebToday = reb.hasOwnProperty(String(i));
  if(lastReb!=null){
    const ev=reb[String(lastReb)];
    html+=`<h3>포트폴리오 비중 <span class="muted">(${D.dates[lastReb]} 리밸런싱 기준)</span></h3>`;
    const ws=Object.entries(ev.weights).sort((a,b)=>b[1]-a[1]);
    html+=`<table><thead><tr><th>자산</th><th>비중</th><th></th></tr></thead><tbody>`;
    ws.forEach(([a,w])=>{html+=`<tr><td>${a}</td><td>${(w*100).toFixed(1)}%</td><td style="text-align:left"><span class="bar" style="width:${Math.round(w*120)}px"></span></td></tr>`;});
    html+=`</tbody></table>`;
  }
  if(isRebToday){
    const ev=reb[String(i)];
    html+=`<div class="reb">📍 이 날짜는 <b>예측·리밸런싱 발생일</b>입니다. 부호정확도 <b>${ev.sign_acc==null?'—':(ev.sign_acc*100).toFixed(0)+'%'}</b> · 랭크IC <b>${ev.ic==null?'—':ev.ic.toFixed(2)}</b> (이번 횡단면 22자산)</div>`;

    // ----- BL 입출력 -----
    const tau=ev.tau, lam=ev['lambda'], ot=ev.omega_type;
    html+=`<h3>Black-Litterman 입력·출력</h3>`;
    html+=`<div class="formula">`+
          `<div><b>사후 수익률:</b> &mu;<sub>BL</sub> = [(&tau;&Sigma;)<sup>-1</sup> + &Omega;<sup>-1</sup>]<sup>-1</sup> [(&tau;&Sigma;)<sup>-1</sup>&Pi; + &Omega;<sup>-1</sup>Q]</div>`+
          `<div><b>사전:</b> &Pi; = &lambda;&Sigma; w<sub>mkt</sub> &nbsp;|&nbsp; <b>view 분산:</b> &Omega;<sub>ii</sub> = ${ot==='Robust'?'&tau;&middot;':''}&sigma;²<sub>i</sub> &middot; max(NRMSE<sub>i</sub>, &epsilon;)²</div>`+
          `<div><b>최적화:</b> w = argmax &mu;<sub>BL</sub>'w - (&lambda;/2) w'&Sigma;w &nbsp; s.t. &sum;w=1, 0&le;w&le;1</div>`+
          `</div>`;
    html+=`<div class="kpi"><div>&tau;<b>${tau<0.01?tau.toExponential(2):tau.toFixed(4)}</b></div>`+
          `<div>&lambda; (위험회피)<b>${lam.toFixed(2)}</b></div>`+
          `<div>&Omega; type<b>${ot}</b></div></div>`;

    html+=`<h3>자산별 BL 계산 표 <span class="muted">(${D.horizon_days}일 horizon)</span></h3>`;
    const rows=D.assets.map(a=>({a,wm:ev.w_mkt[a],s2:ev.sigma2[a],nr:ev.nrmse[a],
        pi:ev.pi[a],q:ev.pred[a],om:ev.omega[a],mu:ev.mu_BL[a],y:ev.actual[a],w:ev.weights[a]||0}))
        .sort((x,y)=>y.mu - x.mu);
    html+=`<table><thead><tr><th>자산</th><th>w<sub>mkt</sub></th><th>&sigma;²</th><th>NRMSE</th>`+
          `<th>&Pi;(사전)</th><th>Q(view)</th><th>&Omega;</th><th>&mu;<sub>BL</sub></th>`+
          `<th>w*</th><th>실제</th></tr></thead><tbody>`;
    rows.forEach(r=>{const ok=(r.y!=null)&&(Math.sign(r.q)===Math.sign(r.y));
      html+=`<tr><td>${r.a}${ok?' ✓':''}</td>`+
            `<td>${(r.wm*100).toFixed(1)}%</td>`+
            `<td>${r.s2.toExponential(1)}</td>`+
            `<td>${r.nr.toFixed(2)}</td>`+
            `<td class="${r.pi>=0?'pos':'neg'}">${fmtPct(r.pi)}</td>`+
            `<td class="${r.q>=0?'pos':'neg'}">${fmtPct(r.q)}</td>`+
            `<td>${r.om.toExponential(1)}</td>`+
            `<td class="${r.mu>=0?'pos':'neg'}"><b>${fmtPct(r.mu)}</b></td>`+
            `<td>${r.w>0?'<b>'+(r.w*100).toFixed(1)+'%</b>':'<span class="muted">·</span>'}</td>`+
            `<td class="${r.y==null?'muted':(r.y>=0?'pos':'neg')}">${r.y==null?'—':fmtPct(r.y)}</td>`+
            `</tr>`;});
    html+=`</tbody></table>`;
    html+=`<p class="muted" style="margin-top:6px;font-size:11px">정렬: &mu;<sub>BL</sub> 내림차순. ✓ = 예측 부호가 실제와 일치. w*는 MVO가 부여한 최종 비중(0인 자산은 ·).</p>`;
  } else {
    html+=`<div class="muted" style="margin-top:8px">이 날짜는 보유(hold) 중입니다. 예측·실제값은 리밸런싱일에 표시됩니다.</div>`;
  }
  p.innerHTML=html;
}

function nearest(e){const rect=cv.getBoundingClientRect();const x=e.clientX-rect.left;const {pw}=plotDims();let i=Math.round((x-PAD.l)/pw*(D.dates.length-1));i=Math.max(0,Math.min(D.dates.length-1,i));selIdx=i;draw();panel();}
cv.addEventListener('click',nearest);
cv.addEventListener('mousemove',e=>{if(e.buttons)nearest(e);});
sel.addEventListener('change',()=>{selName=sel.value;draw();panel();});
legend();resize();panel();
</script></body></html>"""


if __name__ == "__main__":
    main()
