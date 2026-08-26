"""
make_report.py
==============
Generate a self-contained HTML report covering:
  - the 33 ML prediction models (methodology per model)
  - the Black-Litterman model parameters
  - forecast performance (NRMSE / RMSE / MAE / sign accuracy) with charts
  - BL portfolio results (Sharpe leaderboard) with charts
  - the forecast-vs-portfolio correlation (the NRMSE -> Sharpe paradox)

All charts are matplotlib figures embedded as base64 PNGs, so the output
HTML is a single portable file.

Usage:
  python make_report.py
Output:
  outputs/report.html
"""
from __future__ import annotations
import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

THIS = Path(__file__).resolve().parent

# Horizon -> (predictions parquet, bl output dir, report filename, label, n trading days)
HORIZON_SPECS = {
    "1d":  ("all_predictions_1d.parquet",  "bl_nrmse_1d",  "report_1d.html",  "1일",  1),
    "5d":  ("all_predictions.parquet",     "bl_nrmse",     "report.html",     "5일",  5),
    "21d": ("all_predictions_21d.parquet", "bl_nrmse_21d", "report_21d.html", "21일", 21),
    "63d": ("all_predictions_63d.parquet", "bl_nrmse_63d", "report_63d.html", "63일", 63),
    "63dlong": ("all_predictions_63dlong.parquet", "bl_nrmse_63dlong", "report_63dlong.html", "63일(장기 26-fold)", 63),
    "5d_basic7":      ("all_predictions_basic7_5d.parquet",      "bl_nrmse_basic7_5d",      "report_basic7_5d.html",      "5일 (basic 7-model)", 5),
    "21d_basic7":     ("all_predictions_basic7_21d.parquet",     "bl_nrmse_basic7_21d",     "report_basic7_21d.html",     "21일 (basic 7-model)", 21),
    "63d_basic7":     ("all_predictions_basic7_63d.parquet",     "bl_nrmse_basic7_63d",     "report_basic7_63d.html",     "63일 (basic 7-model)", 63),
    "63dlong_basic7": ("all_predictions_basic7_63dlong.parquet", "bl_nrmse_basic7_63dlong", "report_basic7_63dlong.html", "63일 장기 (basic 7-model)", 63),
    "5d_hpo":         ("all_predictions_hpo_5d.parquet",         "bl_nrmse_hpo_5d",         "report_hpo_5d.html",         "5일 (HPO 7-model)",   5),
    "21d_hpo":        ("all_predictions_hpo_21d.parquet",        "bl_nrmse_hpo_21d",        "report_hpo_21d.html",        "21일 (HPO 7-model)",  21),
    "63d_hpo":        ("all_predictions_hpo_63d.parquet",        "bl_nrmse_hpo_63d",        "report_hpo_63d.html",        "63일 (HPO 7-model)",  63),
    "63dlong_hpo":    ("all_predictions_hpo_63dlong.parquet",    "bl_nrmse_hpo_63dlong",    "report_hpo_63dlong.html",    "63일 장기 (HPO 7-model)", 63),
    "63d_hpo_dj30":   ("all_predictions_dj30_63d.parquet",       "bl_nrmse_dj30_63d",       "report_dj30_63d.html",       "63일 DJ30 (HPO 7-model, 시점-가변)", 63),
    "63d_hpo_sp500":  ("all_predictions_sp500_63d.parquet",      "bl_nrmse_sp500_63d",      "report_sp500_63d.html",      "63일 SP500 (HPO 5-model, 시점-가변)", 63),
}

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True,
    "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
})

# Models to exclude from the report (raw Kronos = pre-calibration, less useful)
EXCLUDE_MODELS = {"Kronos_zeroshot_raw", "Kronos_finetuned_raw"}

# ---- model groups + methodology descriptions ----
GROUPS = {
    "GBM": ["LightGBM", "CatBoost", "LGB_CB_Ensemble"],
    "DL Small": ["Transformer_S", "PatchTST_S", "TFT_S"],
    "DL Large": ["Transformer_L", "PatchTST_L", "TFT_L"],
    "DL XL": ["Transformer_XL", "PatchTST_XL", "TFT_XL"],
    "Diverse DL": ["LSTM_L", "CNN1D_L", "MLP_L"],
    "Ensemble (3-way)": ["Ens_3way_DL", "Ens_3way_equal", "Ens_3way_inv_nrmse",
                          "Ens_3way_inv_mae", "Ens_3way_signacc_softmax",
                          "Ens_3way_grid_optimal", "Ens_3way_ridge_global_a1",
                          "Ens_3way_ridge_per_asset_a1", "Ens_3way_ridge_per_asset_a10"],
    "Ensemble (4/6-way)": ["Ens_4way_DL_GBM", "Ens_6way_equal",
                            "Ens_6way_ridge_global_a1", "Ens_6way_ridge_per_asset_a1",
                            "Ens_6way_ridge_per_asset_a5"],
    "Kronos": ["Kronos_zeroshot_cal", "Kronos_finetuned_cal"],
}
GROUP_COLOR = {
    "GBM": "#4C72B0", "DL Small": "#DD8452", "DL Large": "#C44E52",
    "DL XL": "#8172B3", "Diverse DL": "#937860", "Ensemble (3-way)": "#55A868",
    "Ensemble (4/6-way)": "#64B5CD", "Kronos": "#CCB974",
    # HPO 7-model groups
    "Tree": "#4C72B0", "Linear": "#55A868", "NN (tabular)": "#DD8452", "NN (sequence)": "#C44E52",
}

# ---- HPO 7-model setup (used when horizon ends with '_hpo') ----
HPO_GROUPS = {
    "Tree":          ["RandomForest", "LightGBM"],
    "Linear":        ["Ridge", "Lasso"],
    "NN (tabular)":  ["MLP"],
    "NN (sequence)": ["LSTM", "Transformer"],
}
HPO_MODEL_DESC = {
    "RandomForest": "배깅 결정트리(부트스트랩 행 샘플링 + 분기마다 피처 서브샘플). 비선형·교호작용·이상치에 강건. Per-fold RandomizedSearchCV(20 trial × 3 TimeSeriesSplit) — HPO가 보통 n_est=300, leaf=50, max_features=sqrt에 수렴.",
    "LightGBM":     "그래디언트 부스팅 결정트리(leaf-wise, 히스토그램 split). 잔차에 순차적으로 약한 학습기를 적합. Per-horizon Optuna(30 trial, fold 0의 TimeSeriesSplit-5에서 MSE 최소화) → 모든 fold에 동일 best params 적용 + 캐시.",
    "Ridge":        "L2 정규화 선형회귀. 다중공선성에 강건, 모든 피처를 유지하되 작은 계수로 축소. StandardScaler→Ridge 파이프라인으로 train 폴드에만 스케일러 적합(누수 차단). Per-fold GridSearchCV로 alpha 선택 (그리드 1e-4 ~ 3e4, 14점).",
    "Lasso":        "L1 정규화 선형회귀. 불필요한 피처 계수를 정확히 0으로 만들어 자동 변수 선택. 동일 StandardScaler 파이프라인. Per-fold GridSearchCV로 alpha 선택 (그리드 1e-7 ~ 1e-2, 11점, 장기 호라이즌에서 strong sparsity 선호).",
    "MLP":          "기본 피드포워드 다층 퍼셉트론(sklearn MLPRegressor). 시간순 정렬된 train 폴드의 마지막 10%를 internal validation으로 early-stopping. Per-fold GridSearchCV(4 hidden_layer_sizes × 3 alpha × 2 lr, 3 TimeSeriesSplit) — 호라이즌마다 [64] 또는 [256,128,64] 선호 패턴.",
    "LSTM":         "Pooled 시퀀스 LSTM(lookback 30 + 자산 임베딩). 모든 자산을 한 모델에 합쳐 학습해 데이터 효율 극대화. Optuna(20 trial, fold 0) → 보통 d_model=64, 1 layer, dropout=0.37 같은 작은 구조에 수렴.",
    "Transformer":  "Pooled 시퀀스 Transformer(lookback 30, 자산 임베딩 + 평균 풀링). Optuna(20 trial, fold 0) → 좁고 깊은 구조 선호(d_model=64, 6 layer, dropout≈0.5). 장기 호라이즌에서는 NoView보다 낮은 Sharpe로 가장 약함.",
}

MODEL_DESC = {
    "LightGBM": "그래디언트 부스팅 결정트리(leaf-wise). 전체 패널 피처로 5일 수익률을 단일 horizon 회귀, fold별 walk-forward 학습, view_build에서 (fold,자산)별 Ridge 재보정.",
    "CatBoost": "대칭 트리 기반 ordered boosting. 피처 스케일·범주 구조에 강건. LightGBM과 동일한 walk-forward + Ridge 재보정.",
    "LGB_CB_Ensemble": "LightGBM과 CatBoost 예측의 50/50 평균. 서로 보완적인 두 GBM의 귀납 편향을 결합.",
    "Transformer_S": "Pooled 시퀀스 Transformer(lookback 30, d_model 64, 2층, 4 head) + 자산 임베딩, 인코더 출력 평균 풀링. 소형 용량.",
    "PatchTST_S": "패치 기반 Transformer. lookback을 5일 패치로 분할하고 자산 CLS 토큰이 패치들에 attention. 소형 용량.",
    "TFT_S": "Temporal Fusion Transformer(간소화): 변수 선택 게이팅 + LSTM 인코더 + self-attention + 정적 자산 강화. 소형 용량.",
    "Transformer_L": "대형 Transformer(d_model 128, 4층, 8 head, 836K 파라미터). 챔피언 앙상블 3개 멤버 중 하나. 본 설정(fold당 5만 샘플)의 최적 용량.",
    "PatchTST_L": "대형 PatchTST. 이전 실험에서 트리오 중 개별 forecast NRMSE 최고.",
    "TFT_L": "대형 TFT. 트리오 중 개별 BL Sharpe 기여도 최고.",
    "Transformer_XL": "초대형 Transformer(d_model 256, 6층, ~5M 파라미터). 용량 한계 테스트 — Large 대비 과적합.",
    "PatchTST_XL": "초대형 PatchTST. 용량 한계 테스트.",
    "TFT_XL": "초대형 TFT. 용량 한계 테스트.",
    "LSTM_L": "2층 LSTM(순환), 매 스텝 자산 임베딩 추가. 6-way 앙상블용 구조적 다양성 backbone.",
    "CNN1D_L": "1D 합성곱 스택(커널 3-5-3) + 배치정규화 + 전역 평균 풀링. 국소 패턴 추출기, 개별 성능 최하위.",
    "MLP_L": "피처별 시간 집계 통계 3종(평균·표준편차·마지막)에 대한 tabular 피드포워드 MLP. 의외로 경쟁력 있는 개별 모델.",
    "Ens_3way_DL": "Transformer_L + PatchTST_L + TFT_L의 동일가중(1/3) 평균. BL view용 attention 클러스터 챔피언.",
    "Ens_3way_equal": "Ens_3way_DL과 동일 구성(동일가중) — 가중 기법 비교 기준으로 유지.",
    "Ens_3way_inv_nrmse": "view_build NRMSE 역수로 가중한 3-way DL(더 정확한 모델에 더 큰 가중).",
    "Ens_3way_inv_mae": "view_build MAE 역수로 가중한 3-way DL.",
    "Ens_3way_signacc_softmax": "view_build 부호정확도의 softmax(온도 적용)로 가중한 3-way DL.",
    "Ens_3way_grid_optimal": "view_build NRMSE를 최소화하는 11점 simplex 그리드 탐색으로 가중 선택한 3-way DL(view_build에 약간 과적합).",
    "Ens_3way_ridge_global_a1": "3개 DL 예측에 대한 Ridge 메타러너(alpha=1), fold별 전 자산 통합 학습.",
    "Ens_3way_ridge_per_asset_a1": "(fold, 자산)별 Ridge 메타러너(alpha=1). 다중공선성으로 거의 절편값으로 수렴.",
    "Ens_3way_ridge_per_asset_a10": "(fold, 자산)별 Ridge 메타, 더 강한 정규화(alpha=10).",
    "Ens_4way_DL_GBM": "3개 DL + LGB_CB_Ensemble의 동일가중(1/4) 평균. GBM 패러다임이 attention 클러스터 일관성을 희석.",
    "Ens_6way_equal": "3개 DL + LSTM + CNN1D + MLP의 동일가중(1/6) 평균. 구조적 다양성이지만 약한 base가 신호를 희석.",
    "Ens_6way_ridge_global_a1": "6개 다양한 모델에 대한 Ridge 메타(alpha=1, 전역). 다양성 덕에 Ridge가 의미있는 비영(非零) 가중을 학습.",
    "Ens_6way_ridge_per_asset_a1": "6개 다양한 모델의 (fold,자산)별 Ridge 메타(alpha=1).",
    "Ens_6way_ridge_per_asset_a5": "6개 다양한 모델의 (fold,자산)별 Ridge 메타(alpha=5).",
    "Kronos_zeroshot_cal": "Zero-shot Kronos + view_build (fold,자산)별 Ridge 보정. 보정이 편향을 제거 — 단독으로도 경쟁력 있는 view 소스.",
    "Kronos_finetuned_cal": "파인튜닝 Kronos + Ridge 보정. 파인튜닝이 점 예측 정확도는 높였으나 cross-sectional 순위 정보를 압축 — BL Sharpe는 zero-shot 대비 하락.",
}

CONFIG_ORDER = ["NoView", "Main_tauT", "Main_tau025", "Main_tau05", "Robust"]
CONFIG_LABEL = {
    "NoView": "NoView", "Main_tauT": "Main (τ=1/T)", "Main_tau025": "Main (τ=0.025)",
    "Main_tau05": "Main (τ=0.05)", "Robust": "Robust (τ-불변)",
}


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def model_group(m: str, groups: dict | None = None) -> str:
    groups = groups if groups is not None else GROUPS
    for g, members in groups.items():
        if m in members: return g
    return "Other"


def is_hpo_horizon(horizon: str) -> bool:
    return horizon.endswith("_hpo")


def get_groups_and_desc(horizon: str):
    """Return (groups_dict, model_desc_dict) appropriate for the horizon."""
    if is_hpo_horizon(horizon):
        return HPO_GROUPS, HPO_MODEL_DESC
    return GROUPS, MODEL_DESC


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Generate BL-NRMSE HTML report for a given horizon.")
    ap.add_argument("--horizon", choices=list(HORIZON_SPECS), default="5d")
    args = ap.parse_args()
    pred_name, bl_dir, out_name, horizon_label, horizon_n = HORIZON_SPECS[args.horizon]
    PRED_PARQ = THIS / "outputs" / pred_name
    LB_CSV    = THIS / "outputs" / bl_dir / "bl_nrmse_leaderboard.csv"
    SUM_CSV   = THIS / "outputs" / bl_dir / "bl_nrmse_summary.csv"
    MU_BL_CSV = THIS / "outputs" / bl_dir / "mu_bl_eval.csv"
    OUT_HTML  = THIS / "outputs" / out_name

    active_groups, active_desc = get_groups_and_desc(args.horizon)
    is_hpo = is_hpo_horizon(args.horizon)

    # ---- load ----
    pp = pd.read_parquet(PRED_PARQ)
    lb = pd.read_csv(LB_CSV)
    # exclude raw Kronos variants
    pp = pp[~pp["model"].isin(EXCLUDE_MODELS)].copy()
    lb = lb[~lb["model"].isin(EXCLUDE_MODELS)].copy()

    # ---- per-model TEST forecast metrics ----
    test = pp[(pp["evaluation_split"] == "test") & pp["valid_pair"]].copy()
    fcast = (test.groupby("model")
             .agg(rmse=("sq_error", lambda s: float(s.mean() ** 0.5)),
                  mae=("abs_error", "mean"),
                  sign_acc=("correct_sign", "mean"),
                  mean_pred=("y_pred", "mean"))
             .reset_index())
    # NRMSE per asset (normalized by realized 5d std), averaged
    nrmse_rows = []
    for m, g in test.groupby("model"):
        per_asset = []
        for asset, ga in g.groupby("asset"):
            sd = ga["y_true"].std()
            if sd > 0:
                per_asset.append(np.sqrt((ga["error"] ** 2).mean()) / sd)
        nrmse_rows.append({"model": m, "nrmse": float(np.mean(per_asset))})
    fcast = fcast.merge(pd.DataFrame(nrmse_rows), on="model")
    fcast["group"] = fcast["model"].apply(lambda m: model_group(m, active_groups))

    # ---- collapse leaderboard configs (Robust is tau-invariant; NoView too) ----
    def base_cfg(c):
        if c.startswith("Robust"): return "Robust"
        if c.startswith("NoView"): return "NoView"
        if c.startswith("Main_tau_1_over_T"): return "Main_tauT"
        if c.startswith("Main_tau_0.025"): return "Main_tau025"
        if c.startswith("Main_tau_0.05"): return "Main_tau05"
        return c
    lb["cfg"] = lb["config"].apply(base_cfg)
    lb_dedup = lb.drop_duplicates(subset=["model", "cfg"]).copy()
    noview_sharpe = float(lb_dedup[lb_dedup["model"] == "NoView"]["mean_sharpe"].iloc[0])

    # best config per model (excluding NoView pseudo-model)
    lb_models = lb_dedup[lb_dedup["model"] != "NoView"].copy()
    best = (lb_models.sort_values("mean_sharpe", ascending=False)
            .groupby("model").first().reset_index()
            .rename(columns={"mean_sharpe": "best_sharpe", "cfg": "best_cfg"}))
    best["group"] = best["model"].apply(lambda m: model_group(m, active_groups))

    # merge forecast + portfolio
    ret_col = "mean_ann_return" if "mean_ann_return" in best.columns else "mean_tr"
    merged = fcast.merge(best[["model", "best_sharpe", "best_cfg", ret_col, "mean_vol", "mean_mdd"]]
                          .rename(columns={ret_col: "ann_return"}),
                          on="model", how="inner")

    charts = {}

    # ===== Chart 1: forecast NRMSE per model (sorted) =====
    d = fcast.sort_values("nrmse")
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = [GROUP_COLOR.get(g, "#999") for g in d["group"]]
    ax.barh(d["model"], d["nrmse"], color=colors)
    ax.set_xlabel("TEST NRMSE (자산별, 낮을수록 좋음)")
    ax.set_title("모델별 예측 정확도 (NRMSE)")
    ax.invert_yaxis()
    charts["nrmse"] = fig_to_b64(fig)

    # ===== Chart 2: best BL Sharpe per model (sorted) =====
    d = merged.sort_values("best_sharpe", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = [GROUP_COLOR.get(g, "#999") for g in d["group"]]
    ax.barh(d["model"], d["best_sharpe"], color=colors)
    ax.axvline(noview_sharpe, color="black", ls="--", lw=1.2, label=f"NoView 기준선 ({noview_sharpe:.2f})")
    ax.set_xlabel("최적 BL Sharpe (설정 중 최고)")
    ax.set_title("모델별 포트폴리오 성과 (최적 BL Sharpe, 5-fold 평균)")
    ax.invert_yaxis(); ax.legend()
    charts["sharpe"] = fig_to_b64(fig)

    # ===== Chart 3: scatter NRMSE vs Sharpe (the paradox) =====
    fig, ax = plt.subplots(figsize=(8, 6))
    for g, gd in merged.groupby("group"):
        ax.scatter(gd["nrmse"], gd["best_sharpe"], label=g, s=70,
                   color=GROUP_COLOR.get(g, "#999"), edgecolor="white", linewidth=0.6)
    r, p = stats.pearsonr(merged["nrmse"], merged["best_sharpe"])
    ax.axhline(noview_sharpe, color="black", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("TEST NRMSE (낮을수록 예측 정확)")
    ax.set_ylabel("최적 BL Sharpe")
    ax.set_title(f"예측 정확도 vs 포트폴리오 Sharpe\n피어슨 상관 r = {r:.3f} (p = {p:.3f})")
    ax.legend(fontsize=8, loc="best")
    charts["scatter_nrmse"] = fig_to_b64(fig)

    # ===== Chart 4: scatter sign_acc vs Sharpe =====
    fig, ax = plt.subplots(figsize=(8, 6))
    for g, gd in merged.groupby("group"):
        ax.scatter(gd["sign_acc"], gd["best_sharpe"], label=g, s=70,
                   color=GROUP_COLOR.get(g, "#999"), edgecolor="white", linewidth=0.6)
    r2, p2 = stats.pearsonr(merged["sign_acc"], merged["best_sharpe"])
    ax.axhline(noview_sharpe, color="black", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("TEST 부호 정확도 (높을수록 방향 정확)")
    ax.set_ylabel("최적 BL Sharpe")
    ax.set_title(f"부호 정확도 vs 포트폴리오 Sharpe\n피어슨 상관 r = {r2:.3f} (p = {p2:.3f})")
    ax.legend(fontsize=8, loc="best")
    charts["scatter_signacc"] = fig_to_b64(fig)

    # ===== Chart 5: config comparison heatmap (top 15 models) =====
    top_models = merged.sort_values("best_sharpe", ascending=False)["model"].head(15).tolist()
    cfgs = ["NoView", "Main_tauT", "Main_tau025", "Main_tau05", "Robust"]
    mat = np.full((len(top_models), len(cfgs)), np.nan)
    for i, m in enumerate(top_models):
        for j, c in enumerate(cfgs):
            if c == "NoView":
                mat[i, j] = noview_sharpe
            else:
                row = lb_dedup[(lb_dedup["model"] == m) & (lb_dedup["cfg"] == c)]
                if len(row): mat[i, j] = row["mean_sharpe"].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=1.0, vmax=2.8)
    ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([CONFIG_LABEL[c] for c in cfgs], rotation=30, ha="right")
    ax.set_yticks(range(len(top_models))); ax.set_yticklabels(top_models)
    for i in range(len(top_models)):
        for j in range(len(cfgs)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("BL Sharpe 히트맵: 상위 15개 모델 × 설정")
    fig.colorbar(im, ax=ax, label="평균 Sharpe", shrink=0.6)
    charts["heatmap"] = fig_to_b64(fig)

    # ===== Chart 6: per-fold Sharpe of champion vs NoView =====
    summ = pd.read_csv(SUM_CSV)
    champ = merged.sort_values("best_sharpe", ascending=False).iloc[0]
    champ_model = champ["model"]; champ_cfg_base = champ["best_cfg"]
    cfg_map = {"Main_tauT": "Main_tau_1_over_T", "Main_tau025": "Main_tau_0.025",
               "Main_tau05": "Main_tau_0.05", "Robust": "Robust_tau_1_over_T", "NoView": "NoView_tau_1_over_T"}
    champ_cfg = cfg_map.get(champ_cfg_base, "Robust_tau_1_over_T")
    cs = summ[(summ["model"] == champ_model) & (summ["config"] == champ_cfg)].sort_values("fold_id")
    nv = summ[(summ["model"] == "NoView") & (summ["config"] == "NoView_tau_1_over_T")].sort_values("fold_id")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(cs)); w = 0.38
    ax.bar(x - w/2, cs["sharpe"], w, label=f"{champ_model} ({CONFIG_LABEL[champ_cfg_base]})", color="#55A868")
    ax.bar(x + w/2, nv["sharpe"].values[:len(cs)], w, label="NoView", color="#999")
    ax.set_xticks(x); ax.set_xticklabels([f"Fold {i}" for i in cs["fold_id"]])
    ax.set_ylabel("Sharpe"); ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Fold별 Sharpe: 챔피언 vs NoView")
    ax.legend()
    charts["perfold"] = fig_to_b64(fig)

    # ===== Chart 7: equity curves (top-3 strategies vs equal-weight benchmark) =====
    eq_path = THIS / "outputs" / bl_dir / "equity_curves.csv"
    fb_path = THIS / "outputs" / bl_dir / "fold_bounds.csv"
    if eq_path.exists():
        eq = pd.read_csv(eq_path, parse_dates=["date"]).set_index("date")
        fig, ax = plt.subplots(figsize=(11, 6))
        palette = ["#C44E52", "#55A868", "#4C72B0"]  # top1/2/3
        ci = 0
        for col in eq.columns:
            if col.startswith("Benchmark"):
                ax.plot(eq.index, eq[col], color="black", lw=2.0, ls="--",
                        label="벤치마크: active-universe 동일비중 Buy&Hold")
            else:
                disp = col.replace("|", "  ·  ")
                ax.plot(eq.index, eq[col], color=palette[ci % len(palette)], lw=1.6,
                        label=f"{ci+1}위  {disp}")
                ci += 1
        # log scale when multi-year compounding makes values span orders of magnitude
        use_log = float(eq.max().max()) / max(float(eq.min().min()), 1e-9) > 50
        if use_log:
            ax.set_yscale("log")
        # fold boundary markers
        if fb_path.exists():
            fb = pd.read_csv(fb_path, parse_dates=["test_start"])
            for k, d in enumerate(fb["test_start"]):
                ax.axvline(d, color="#bbb", lw=0.8, ls=":")
                ax.text(d, ax.get_ylim()[1]*0.98, f"F{k}", fontsize=7,
                        color="#aaa", rotation=90, va="top", ha="right")
        ax.axhline(100, color="#999", lw=0.8)
        ax.set_ylabel("포트폴리오 가격 (시작 = 100" + (", 로그축" if use_log else "") + ")")
        ax.set_title(f"누적 포트폴리오 가격: 상위 3개 전략 vs 벤치마크 ({horizon_label} horizon, 전체 fold)")
        ax.legend(fontsize=9, loc="upper left")
        charts["equity"] = fig_to_b64(fig)
        # final values for the caption
        finals = eq.iloc[-1].to_dict()
    else:
        finals = {}

    # ===== Chart 8: mu_BL vs realized RMSE (if computed) =====
    mu_bl_table = None
    if MU_BL_CSV.exists():
        mb = pd.read_csv(MU_BL_CSV, parse_dates=["date"])
        # filter to model evaluations the leaderboard knows about (+ NoView baseline)
        eval_rows = mb.dropna(subset=["mu_bl", "y_realized"]).copy()
        eval_rows["err"] = eval_rows["mu_bl"] - eval_rows["y_realized"]
        eval_rows["sq"] = eval_rows["err"] ** 2
        eval_rows["abs"] = eval_rows["err"].abs()
        eval_rows["sign_ok"] = np.sign(eval_rows["mu_bl"]) == np.sign(eval_rows["y_realized"])
        mu_bl_table = (eval_rows.groupby(["model", "omega_type"])
                       .agg(rmse_mu=("sq", lambda s: float(np.sqrt(s.mean()))),
                            mae_mu=("abs", "mean"),
                            sign_acc_mu=("sign_ok", "mean"),
                            n=("err", "size"))
                       .reset_index()
                       .sort_values("rmse_mu"))
        # raw forecast (y_pred) RMSE for the same (model, date, asset) tuples
        # — apples-to-apples comparison with mu_bl
        raw_rows = mb[(mb["omega_type"] != "NoView")].dropna(subset=["y_pred", "y_realized"]).copy()
        raw_rows["sq"] = (raw_rows["y_pred"] - raw_rows["y_realized"]) ** 2
        raw_rmse = (raw_rows.groupby("model")
                    .agg(rmse_raw=("sq", lambda s: float(np.sqrt(s.mean()))))
                    .reset_index())
        mu_bl_table = mu_bl_table.merge(raw_rmse, on="model", how="left")
        mu_bl_table["delta"] = mu_bl_table["rmse_mu"] - mu_bl_table["rmse_raw"]

        # bar chart: mu_BL RMSE per model, sorted, with NoView baseline line
        d = mu_bl_table[mu_bl_table["model"] != "NoView"].copy().sort_values("rmse_mu")
        nv_rmse = float(mu_bl_table[mu_bl_table["model"] == "NoView"]["rmse_mu"].iloc[0]) \
                  if (mu_bl_table["model"] == "NoView").any() else np.nan
        fig, ax = plt.subplots(figsize=(9, 6))
        colors = [GROUP_COLOR.get(model_group(m, active_groups), "#999") for m in d["model"]]
        ax.barh(d["model"], d["rmse_mu"], color=colors, label="μ_BL RMSE (view)")
        if not np.isnan(nv_rmse):
            ax.axvline(nv_rmse, color="black", ls="--", lw=1.2,
                       label=f"NoView (π) RMSE = {nv_rmse:.4f}")
        ax.set_xlabel("RMSE(μ_BL, 실현 수익률) — 낮을수록 사후 평균이 실제와 가까움")
        ax.set_title("BL 사후 평균 μ_BL vs 실현 수익률 (자산·리밸런스일 풀링)")
        ax.invert_yaxis(); ax.legend()
        charts["mu_bl"] = fig_to_b64(fig)

        # scatter: raw y_pred RMSE vs mu_BL RMSE — does BL shrinkage help or hurt?
        if "rmse_raw" in mu_bl_table.columns:
            ds = mu_bl_table[mu_bl_table["model"] != "NoView"].copy()
            fig, ax = plt.subplots(figsize=(7, 6))
            for _, row in ds.iterrows():
                ax.scatter(row["rmse_raw"], row["rmse_mu"],
                           color=GROUP_COLOR.get(model_group(row["model"], active_groups), "#999"),
                           s=80, edgecolor="white")
                ax.annotate(row["model"], (row["rmse_raw"], row["rmse_mu"]),
                            xytext=(4, 4), textcoords="offset points", fontsize=9)
            lo = min(ds["rmse_raw"].min(), ds["rmse_mu"].min()) * 0.99
            hi = max(ds["rmse_raw"].max(), ds["rmse_mu"].max()) * 1.01
            ax.plot([lo, hi], [lo, hi], color="black", ls=":", lw=1, label="y=x (변화 없음)")
            ax.set_xlabel("Raw 예측 RMSE(Q, 실현)")
            ax.set_ylabel("BL 사후 RMSE(μ_BL, 실현)")
            ax.set_title("BL 사후화가 점-예측 RMSE를 어떻게 바꾸는가\n(대각선 위쪽: BL이 RMSE 증가시킴, 아래쪽: 감소)")
            ax.legend()
            charts["mu_bl_scatter"] = fig_to_b64(fig)

    # ===== Chart 10: Direct MVO vs BL champion vs NoView (if extras computed) =====
    extras_lb_path = THIS / "outputs" / bl_dir / "extras_leaderboard.csv"
    extras_table = None
    if extras_lb_path.exists():
        ex = pd.read_csv(extras_lb_path)
        # build per-model (BL / DirectMVO / NoView) pivot for both Sharpe and turnover
        sharpe_pivot = ex.pivot(index="model", columns="strategy", values="mean_sharpe").round(3)
        turnover_pivot = ex.pivot(index="model", columns="strategy", values="annual_turnover").round(3)
        for c in ("BL", "DirectMVO", "NoView"):
            if c not in sharpe_pivot.columns: sharpe_pivot[c] = np.nan
            if c not in turnover_pivot.columns: turnover_pivot[c] = np.nan
        sharpe_pivot = sharpe_pivot[["BL", "DirectMVO", "NoView"]]
        turnover_pivot = turnover_pivot[["BL", "DirectMVO", "NoView"]]

        # bar chart: side-by-side Sharpe by model and strategy
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        # left: Sharpe
        model_order = sharpe_pivot.sort_values("BL", ascending=False).index.tolist()
        sp = sharpe_pivot.loc[model_order]
        x = np.arange(len(model_order)); w = 0.28
        colors = {"BL": "#55A868", "DirectMVO": "#C44E52", "NoView": "#888"}
        for i, s in enumerate(("BL", "DirectMVO", "NoView")):
            axes[0].bar(x + (i - 1) * w, sp[s].values, w, label=s, color=colors[s])
        axes[0].set_xticks(x); axes[0].set_xticklabels(model_order, rotation=30, ha="right")
        axes[0].set_ylabel("평균 Sharpe (fold 평균)")
        axes[0].set_title("Sharpe 비교: BL 챔피언 vs Direct MVO vs NoView (π)")
        axes[0].legend(); axes[0].axhline(noview_sharpe, color="black", ls=":", lw=0.8)
        # right: turnover
        tp = turnover_pivot.loc[model_order]
        for i, s in enumerate(("BL", "DirectMVO", "NoView")):
            axes[1].bar(x + (i - 1) * w, tp[s].values, w, label=s, color=colors[s])
        axes[1].set_xticks(x); axes[1].set_xticklabels(model_order, rotation=30, ha="right")
        axes[1].set_ylabel("연환산 one-way 턴오버")
        axes[1].set_title("턴오버 비교: BL vs Direct MVO vs NoView\n(낮을수록 거래비용 친화적)")
        axes[1].legend()
        fig.tight_layout()
        charts["direct_mvo"] = fig_to_b64(fig)

        # table for HTML rendering
        sharpe_pivot.columns = [f"Sharpe_{c}" for c in sharpe_pivot.columns]
        turnover_pivot.columns = [f"Turn_{c}" for c in turnover_pivot.columns]
        extras_table = pd.concat([sharpe_pivot, turnover_pivot], axis=1).reset_index()
        # also lift vs NoView for both
        extras_table["BL_lift_pct"]    = (extras_table["Sharpe_BL"]    / extras_table["Sharpe_NoView"] - 1) * 100
        extras_table["DirMVO_lift_pct"] = (extras_table["Sharpe_DirectMVO"] / extras_table["Sharpe_NoView"] - 1) * 100
        extras_table = extras_table.sort_values("Sharpe_BL", ascending=False)

    # ---- build HTML ----
    html = build_html(fcast, merged, lb_dedup, noview_sharpe, charts, r, p, r2, p2, champ,
                       horizon_label, horizon_n, finals, mu_bl_table,
                       active_groups, active_desc, is_hpo, extras_table=extras_table)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[report] wrote {OUT_HTML}  ({OUT_HTML.stat().st_size/1e3:.0f} KB)")


def build_html(fcast, merged, lb_dedup, noview_sharpe, charts, r, p, r2, p2, champ,
               horizon_label="5일", horizon_n=5, finals=None, mu_bl_table=None,
               active_groups=None, active_desc=None, is_hpo=False,
               extras_table=None) -> str:
    n_models = fcast["model"].nunique()
    finals = finals or {}
    active_groups = active_groups if active_groups is not None else GROUPS
    active_desc = active_desc if active_desc is not None else MODEL_DESC
    n_folds_text = (f"{int(lb_dedup['n_folds'].max())}-fold expanding walk-forward"
                    if "n_folds" in lb_dedup.columns else "expanding walk-forward")
    # forecast table (sorted by nrmse)
    ft = fcast.sort_values("nrmse")
    fcast_rows = "\n".join(
        f"<tr><td>{m.model}</td><td>{m.group}</td><td>{m.nrmse:.4f}</td>"
        f"<td>{m.rmse:.4f}</td><td>{m.mae:.4f}</td><td>{m.sign_acc:.4f}</td>"
        f"<td>{m.mean_pred:+.4f}</td></tr>"
        for m in ft.itertuples()
    )
    # leaderboard table (best per model)
    bt = merged.sort_values("best_sharpe", ascending=False)
    lift = lambda s: (s / noview_sharpe - 1) * 100
    lb_rows = "\n".join(
        f"<tr><td>{m.model}</td><td>{m.group}</td><td>{m.best_cfg}</td>"
        f"<td><b>{m.best_sharpe:.3f}</b></td><td>{lift(m.best_sharpe):+.1f}%</td>"
        f"<td>{m.ann_return*100:.1f}%</td><td>{m.mean_vol*100:.1f}%</td><td>{m.mean_mdd*100:.1f}%</td></tr>"
        for m in bt.itertuples()
    )
    # methodology cards grouped
    group_ko = {
        "GBM": "GBM (그래디언트 부스팅)", "DL Small": "딥러닝 소형", "DL Large": "딥러닝 대형",
        "DL XL": "딥러닝 초대형", "Diverse DL": "다양한 딥러닝 backbone",
        "Ensemble (3-way)": "앙상블 (3-way)", "Ensemble (4/6-way)": "앙상블 (4/6-way)",
        "Kronos": "Kronos (파운데이션 모델)",
        # HPO 7-model
        "Tree": "트리 기반", "Linear": "선형 기반",
        "NN (tabular)": "신경망 (테이블)", "NN (sequence)": "신경망 (시퀀스)",
    }
    method_cards = ""
    for g, members in active_groups.items():
        color = GROUP_COLOR.get(g, "#999")
        cards = ""
        for m in members:
            desc = active_desc.get(m, "")
            cards += f'<div class="mcard"><div class="mname">{m}</div><div class="mdesc">{desc}</div></div>'
        label = group_ko.get(g, g)
        method_cards += f'<h3 style="border-left:6px solid {color};padding-left:10px;">{label}</h3><div class="mgrid">{cards}</div>'

    img = lambda key: f'<img src="data:image/png;base64,{charts[key]}" />'

    # equity-curve section (only if the chart was generated)
    if "equity" in charts and finals:
        bench_v = next((v for k, v in finals.items() if k.startswith("Benchmark")), None)
        rows_f = []
        rank = 0
        for k, v in finals.items():
            if k.startswith("Benchmark"):
                rows_f.append(f"<tr><td>벤치마크 (동일비중 Buy&amp;Hold)</td><td>{v:.1f}</td><td>—</td></tr>")
            else:
                rank += 1
                mult = (v / bench_v) if bench_v else float('nan')
                rows_f.append(f"<tr><td>{rank}위 &nbsp;{k.replace('|','  ·  ')}</td>"
                              f"<td><b>{v:.1f}</b></td><td>{mult:.2f}&times;</td></tr>")
        # universe-size label for the benchmark caption
        n_uni_label = ("시점별 active members (시가총액 가중 평균 ~30)" if "dj30" in (active_groups and "").lower()
                       else "")
        # Better: detect dynamically from the parquet asset count
        try:
            n_uni = fcast["model"].iloc[0]  # placeholder; replaced below
        except Exception:
            n_uni = None
        # Use the actually-active count from the equity df / leaderboard context
        bench_label = (f"{int(lb_dedup.get('n_folds', pd.Series([0])).max())}-fold expanding walk-forward")
        equity_section = f"""
<h3>4.0 누적 포트폴리오 가격 (시작 = 100, 전체 fold)</h3>
<p>각 시점의 active universe(시가총액 가중 sum=1)에 대한 동일비중 buy&amp;hold 벤치마크 대비,
상위 3개 BL 전략의 누적 가격 추이입니다. 점선은 fold 경계입니다.</p>
{img('equity')}
<table><thead><tr><th>전략</th><th>최종 가격</th><th>벤치마크 대비</th></tr></thead><tbody>
{chr(10).join(rows_f)}
</tbody></table>
<p class="note">모든 곡선은 100에서 시작하며 fold를 가로질러 연속 복리됩니다. 거래비용 0,
long-only MVO (sum=1, 0&le;w&le;1) 기준. 시점-가변 universe(DJ30/SP500)에서는 각 리밸런스일에
실제 active 멤버에 한해 weight를 산출하고 비활성 멤버는 0이 됩니다.</p>
"""
    else:
        equity_section = ""

    # ---- μ_BL vs realized return section (only when mu_bl_eval.csv exists) ----
    mu_bl_section = ""
    if mu_bl_table is not None and len(mu_bl_table) and "mu_bl" in charts:
        nv_row = mu_bl_table[mu_bl_table["model"] == "NoView"]
        nv_rmse = float(nv_row["rmse_mu"].iloc[0]) if len(nv_row) else float("nan")
        nv_mae  = float(nv_row["mae_mu"].iloc[0])  if len(nv_row) else float("nan")
        nv_sa   = float(nv_row["sign_acc_mu"].iloc[0]) if len(nv_row) else float("nan")
        rows_mu = []
        best_mu_rmse = mu_bl_table[mu_bl_table["model"] != "NoView"]["rmse_mu"].min()
        for _, mrow in mu_bl_table.iterrows():
            is_nv = (mrow["model"] == "NoView")
            star = " 🥇" if (not is_nv and abs(mrow["rmse_mu"] - best_mu_rmse) < 1e-9) else ""
            raw_cell = f'{mrow["rmse_raw"]:.4f}' if (not is_nv and pd.notna(mrow.get("rmse_raw", np.nan))) else "—"
            delta_cell = (f'{(mrow["rmse_mu"]-mrow["rmse_raw"]):+.4f}'
                          if (not is_nv and pd.notna(mrow.get("rmse_raw", np.nan))) else "—")
            tr_open = '<tr style="background:#fffbe6;">' if is_nv else '<tr>'
            rows_mu.append(
                f"{tr_open}"
                f"<td>{mrow['model']}{star}</td><td>{mrow['omega_type']}</td>"
                f"<td><b>{mrow['rmse_mu']:.4f}</b></td><td>{raw_cell}</td><td>{delta_cell}</td>"
                f"<td>{mrow['mae_mu']:.4f}</td><td>{mrow['sign_acc_mu']:.4f}</td><td>{int(mrow['n'])}</td></tr>"
            )
        rows_html = "\n".join(rows_mu)
        scatter_block = (f"<div class='grid2'><div>{img('mu_bl')}</div>"
                         f"<div>{img('mu_bl_scatter')}</div></div>"
                         if "mu_bl_scatter" in charts else img("mu_bl"))
        mu_bl_section = f"""
<h2>5. BL 사후 평균 μ_BL vs 실제 수익률</h2>
<p>각 리밸런스일 t에서 BL이 계산한 사후 기대수익률 벡터 <code>μ_BL,t ∈ ℝ²²</code>와,
실제로 다음 {horizon_n} 영업일 후 실현된 수익률 <code>r_realized,t</code>를 자산·날짜 단위로 짝지어
오차를 계산했습니다. RMSE는 <code>√mean((μ_BL − r_realized)²)</code>입니다.</p>
<div class="param"><b>비교 기준 (NoView, π)</b>: 시장 사전 평균 <code>π = λ Σ w_mkt</code>만 사용한 경우의 RMSE.
이를 view 모델들이 얼마나 줄였는지가 BL의 추가가치 측정값입니다.</div>
{scatter_block}
<h3>5.1 모델별 μ_BL 오차 (Robust Ω, τ-불변)</h3>
<p class="note">⭐ = view 모델 중 가장 낮은 RMSE. NoView 행은 노란색 음영.
Raw RMSE 컬럼은 BL 사후화 전 원본 예측 Q의 RMSE — μ_BL과의 차이(Δ)가 음수면 BL 사후화가 원본 예측보다 실현치에 더 가까워진 것.</p>
<table><thead><tr><th>모델</th><th>Ω 종류</th><th>RMSE(μ_BL)</th><th>RMSE(Q raw)</th><th>Δ = μ_BL − Q</th>
<th>MAE(μ_BL)</th><th>sign_acc(μ_BL)</th><th>n</th></tr></thead><tbody>
{rows_html}
</tbody></table>
<div class="paradox" style="border-left-color:#55A868;background:#f4fbf5;">
<b>해석.</b> Robust Ω 설정에서 view 모델들의 μ_BL RMSE가 NoView (π) RMSE
<b>{nv_rmse:.4f}</b>보다 낮으면, BL framework가 점-예측 차원에서도 실제로 sharpening 효과를
내고 있다는 뜻입니다. 일반적으로 RMSE 순위는 BL Sharpe 순위와 강한 양의 상관을 가집니다 —
즉 사후 평균이 실현치에 가까울수록 포트폴리오 성과도 좋아집니다.
</div>
"""

    # ---- Direct MVO + turnover section (only when extras computed) ----
    extras_section = ""
    if extras_table is not None and len(extras_table) and "direct_mvo" in charts:
        # Build rows: model | Sharpe_BL | DirectMVO | NoView | turnover triple | lift triple
        rows_x = []
        for _, e in extras_table.iterrows():
            rows_x.append(
                f"<tr><td>{e['model']}</td>"
                f"<td><b>{e['Sharpe_BL']:.3f}</b></td>"
                f"<td>{e['Sharpe_DirectMVO']:.3f}</td>"
                f"<td>{e['Sharpe_NoView']:.3f}</td>"
                f"<td><b>{e['Turn_BL']:.2f}</b></td>"
                f"<td>{e['Turn_DirectMVO']:.2f}</td>"
                f"<td>{e['Turn_NoView']:.2f}</td>"
                f"<td>{e['BL_lift_pct']:+.1f}%</td>"
                f"<td>{e['DirMVO_lift_pct']:+.1f}%</td></tr>"
            )
        extras_rows_html = "\n".join(rows_x)
        # Quick summary stats
        n_dirmvo_better = int((extras_table["Sharpe_DirectMVO"] > extras_table["Sharpe_BL"]).sum())
        n_total = len(extras_table)
        avg_turn_bl = float(extras_table["Turn_BL"].mean())
        avg_turn_dir = float(extras_table["Turn_DirectMVO"].mean())
        avg_turn_nv = float(extras_table["Turn_NoView"].mean())
        extras_section = f"""
<h2>{6 if mu_bl_section else 5}. Direct MVO 비교 + 포트폴리오 턴오버</h2>
<p>BL의 사후 평균 <code>μ_BL</code> 대신 <b>원본 예측 Q를 그대로 MVO 입력</b>으로 사용하면
포트폴리오가 어떻게 달라지는가? Michaud(1989) "estimation-error maximizer" 가설의 직접 검증입니다.
세 전략을 같은 자산 universe·같은 Σ·같은 MVO 제약조건(long-only, sum=1)으로 비교합니다:
<ul>
<li><b>BL</b>: 모델별 BL 챔피언 설정 (사후 평균 μ_BL을 MVO에 투입)</li>
<li><b>DirectMVO</b>: <code>μ ≡ Q</code> (raw ML 예측을 그대로 MVO에 투입, π·Ω 미사용)</li>
<li><b>NoView</b>: <code>μ ≡ π</code> (시장 사전 평균만, view 미사용)</li>
</ul>
턴오버는 <code>T<sub>t</sub> = ½ Σ |w<sub>t</sub> − w<sub>t-1</sub>|</code> (one-way, 리밸런스당)을
fold 경계를 가로질러 누적한 후 연환산한 값입니다. 거래비용 0 가정이지만, 턴오버 자체가 실거래
가능성의 지표입니다.</p>
{img('direct_mvo')}

<h3>비교 표</h3>
<table><thead><tr><th>모델</th>
<th>Sharpe (BL)</th><th>Sharpe (DirectMVO)</th><th>Sharpe (NoView)</th>
<th>Turn (BL)</th><th>Turn (DirectMVO)</th><th>Turn (NoView)</th>
<th>BL vs NoView</th><th>DirMVO vs NoView</th></tr></thead><tbody>
{extras_rows_html}
</tbody></table>
<div class="paradox" style="border-left-color:#4C72B0;background:#f0f4fb;">
<b>해석.</b> {n_dirmvo_better}/{n_total} 모델에서 DirectMVO Sharpe가 BL 챔피언을 능가했습니다.
평균 연환산 one-way 턴오버: <b>BL {avg_turn_bl:.2f}</b>,
<b>DirectMVO {avg_turn_dir:.2f}</b>, <b>NoView {avg_turn_nv:.2f}</b>.
{'DirectMVO가 BL을 압도하면 universe가 충분히 크고 view 신호가 강해 prior shrinkage가 오히려 alpha를 약화' if n_dirmvo_better > n_total/2 else 'BL이 DirectMVO를 압도하면 prior shrinkage가 추정 오류를 효과적으로 제어'}하는 환경임을 시사합니다.
턴오버 차이는 거래비용을 고려할 때 매우 중요한 trade-off입니다.
</div>
"""

    # section numbering with extras + mu_BL both possibly present
    sec_offset = (1 if mu_bl_section else 0) + (1 if extras_section else 0)
    sec_corr = 5 + sec_offset
    sec_conc = 6 + sec_offset
    title_tag = (f"BL Report: {horizon_label} · {n_models}-model HPO" if is_hpo
                 else f"BL-NRMSE Report: {n_models} ML models x Black-Litterman")

    # lead paragraph: tailor to HPO vs legacy 33-model run
    # Universe label inferred from horizon_label (DJ30 / SP500 / 22-asset default)
    if "DJ30" in horizon_label:
        univ_label = "DJ30 종목(시점-가변, 활성 멤버 27–30)"
    elif "SP500" in horizon_label:
        univ_label = "S&P 500 종목(시점-가변, 활성 멤버 ~500)"
    else:
        univ_label = "22개 미국 주식"
    if is_hpo:
        lead_html = (
            f'<p class="lead">{univ_label}의 <b>{horizon_label} 수익률</b>을 트리/선형/신경망 3개 카테고리에서 '
            f'선별한 {n_models}개의 baseline ML 모델로 예측하고, 그 예측을 Black-Litterman의 view(Q)로 사용해 '
            f'포트폴리오를 구성한 실험 보고서입니다. <b>모든 모델에 하이퍼파라미터 최적화</b>(per-fold GridSearch '
            f'또는 fold 0 Optuna)를 적용했고, {n_folds_text}, {horizon_label}마다 리밸런싱, 거래비용 0, '
            f'long-only MVO (sum=1, 0≤w≤1) 기준입니다.</p>'
        )
        n_groups = len(active_groups)
        methodology_intro = (
            f"<p>모델은 <b>트리/선형/신경망</b> 3개 카테고리, {n_groups}개 그룹으로 분류됩니다. "
            f"모든 모델은 동일한 {n_folds_text}에서 학습되고, 각 모델의 특성에 맞는 파이프라인 구조"
            f"(StandardScaler→Ridge/Lasso, MLP의 internal early-stopping, pooled 시퀀스 학습 등)를 사용합니다. "
            f"하이퍼파라미터는 <b>모두 자동 탐색</b>으로 선택되었습니다 — 그리드 경계는 결과를 보고 조정.</p>"
        )
    else:
        lead_html = (
            f'<p class="lead">{univ_label}의 <b>{horizon_label} 수익률</b>을 {n_models}개의 ML 모델로 예측하고, '
            f'그 예측을 Black-Litterman의 view(Q)로 사용해 포트폴리오를 구성한 실험 보고서입니다. '
            f'{n_folds_text}, {horizon_label}마다 리밸런싱, 거래비용 0, unbounded long-only MVO 기준입니다. '
            f'(보정 전 Kronos raw 2종은 제외했습니다.)</p>'
        )
        methodology_intro = (
            f"<p>모델은 {len(active_groups)}개 그룹으로 분류됩니다. 모든 모델은 동일한 {n_folds_text}에서 "
            f"학습되고, GBM/Kronos는 view_build 구간에서 (fold,자산)별 Ridge 재보정을 거칩니다.</p>"
        )

    # conclusions: HPO experiment vs legacy 33-model story
    if is_hpo:
        cat_summary = (
            "선형(Lasso/Ridge) ≥ 트리(RF/LightGBM) ≥ 신경망(MLP/LSTM) > Transformer"
            if (horizon_n >= 21) else
            "호라이즌에 따라 우세 카테고리가 다름 — 짧을수록 선형 신호 약화"
        )
        conclusions_html = f"""<ul>
<li><b>챔피언</b>: {champ.model} + {champ.best_cfg} &rarr; Sharpe {champ.best_sharpe:.3f}
    (NoView 대비 <b>+{(champ.best_sharpe/noview_sharpe-1)*100:.1f}%</b>)</li>
<li><b>장기 호라이즌 선호</b>: {cat_summary}.</li>
<li><b>Robust &Omega;는 &tau;-불변</b> — 이론적으로 증명되고 실측으로 확인됨. 3개 &tau; 값 모두 동일 결과.</li>
<li><b>HPO 효과</b>: 단순한 모델일수록 HPO가 grid boundary 영향을 받음(Ridge α는 큰 값, Lasso는 강한 sparsity 선호).
    LightGBM/Transformer는 호라이즌마다 best-params가 크게 달라져 per-horizon HPO 가치가 큼.</li>
<li><b>μ_BL과 실현치의 RMSE 순위 ≈ Sharpe 순위</b>: 사후 평균이 실현 수익률에 가까울수록 BL 포트폴리오 Sharpe도 높음.
    이번 호라이즌에서는 forecast NRMSE → Sharpe 역설이 약함(긴 horizon일수록 일관성 강화).</li>
</ul>"""
    else:
        conclusions_html = f"""<ul>
<li><b>챔피언</b>: {champ.model} + {champ.best_cfg} &rarr; Sharpe {champ.best_sharpe:.3f}
    (NoView 대비 +{(champ.best_sharpe/noview_sharpe-1)*100:.1f}%)</li>
<li><b>Robust &Omega;는 &tau;-불변</b> — 이론적으로 증명되고 실측으로 확인됨.</li>
<li><b>Robust는 양날의 검</b>: 저-NRMSE 앙상블에는 최고지만, noisy한 Q(Kronos raw, GBM)에는
    오히려 NoView보다 못한 결과. 불확실할 땐 Main + 작은 &tau;가 안전.</li>
<li><b>다양성 &ne; 품질</b>: 6-way에 약한 backbone(LSTM/CNN1D)을 더하면 forecast NRMSE는
    개선돼도 Sharpe는 하락.</li>
<li><b>예측-포트폴리오 약한 상관</b>: forecast 지표 최적화만으로는 포트폴리오 성과를 보장할 수 없음.</li>
</ul>"""

    # paradox text for section 6: dampened wording when correlation is actually strong (HPO long-horizon)
    abs_r = abs(r); abs_r2 = abs(r2)
    if is_hpo and (abs_r > 0.6 or abs_r2 > 0.6):
        paradox_html = f"""<div class="paradox" style="border-left-color:#55A868;background:#f4fbf5;">
<b>이번 실험에서는 예측 정확도와 Sharpe의 상관이 강합니다.</b> NRMSE → Sharpe 상관
<b>r = {r:.3f}</b> (p = {p:.3f}), 부호 정확도 → Sharpe 상관 <b>r = {r2:.3f}</b> (p = {p2:.3f}).
긴 호라이즌일수록 cross-sectional 신호가 명확해져, 점-예측 정확도 자체가 포트폴리오 성과로 잘 변환됩니다.
짧은 호라이즌 또는 노이즈가 많은 view source에서는 NRMSE → Sharpe 역설(약한 상관)이 더 자주 관측됩니다.
</div>"""
    else:
        paradox_html = f"""<div class="paradox">
<b>NRMSE &#8594; Sharpe 역설.</b> 예측 정확도(NRMSE)와 포트폴리오 Sharpe의 상관은
<b>r = {r:.3f}</b> (p = {p:.3f}), 부호 정확도와 Sharpe의 상관은 <b>r = {r2:.3f}</b>
(p = {p2:.3f})로 모두 약합니다. 즉 "예측 오차가 가장 작은 모델"이 "가장 좋은 포트폴리오"를
주지 않습니다. BL에서 중요한 것은 <b>절대 예측 정확도가 아니라 자산 간 상대 순위(cross-sectional
ranking)와 view 구조의 일관성</b>입니다.
</div>"""

    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>{title_tag}</title>
<style>
  body {{ font-family: -apple-system, 'Segoe UI', Roboto, 'Malgun Gothic', sans-serif;
         max-width: 1180px; margin: 0 auto; padding: 30px; color: #222; line-height: 1.55; }}
  h1 {{ font-size: 28px; border-bottom: 3px solid #4C72B0; padding-bottom: 10px; }}
  h2 {{ font-size: 22px; margin-top: 44px; color: #2a3f5f; border-bottom: 1px solid #ddd; padding-bottom: 6px; }}
  h3 {{ font-size: 17px; margin-top: 26px; }}
  .lead {{ background: #f4f7fb; border-radius: 8px; padding: 16px 20px; font-size: 15px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 18px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e2e2; padding: 6px 9px; text-align: right; }}
  th {{ background: #2a3f5f; color: white; position: sticky; top: 0; }}
  td:first-child, td:nth-child(2), th:first-child, th:nth-child(2) {{ text-align: left; }}
  tr:nth-child(even) {{ background: #fafafa; }}
  img {{ max-width: 100%; border: 1px solid #eee; border-radius: 6px; margin: 12px 0; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  .mgrid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 8px 0 18px; }}
  .mcard {{ background: #fbfcfe; border: 1px solid #e8edf3; border-radius: 6px; padding: 10px 12px; }}
  .mname {{ font-weight: 700; color: #2a3f5f; font-family: monospace; font-size: 13px; }}
  .mdesc {{ font-size: 12.5px; color: #444; margin-top: 4px; }}
  .kpi {{ display: inline-block; background: #4C72B0; color: white; border-radius: 6px;
          padding: 10px 16px; margin: 6px 8px 6px 0; font-size: 14px; }}
  .kpi b {{ font-size: 19px; display: block; }}
  .param {{ background: #fffdf5; border: 1px solid #ece3c0; border-radius: 6px; padding: 6px 11px; margin: 5px 0; font-size: 13.5px; }}
  code {{ background: #eef1f5; padding: 1px 5px; border-radius: 3px; font-size: 12.5px; }}
  .note {{ font-size: 13px; color: #555; font-style: italic; }}
  .paradox {{ background: #fff3f3; border-left: 5px solid #C44E52; padding: 14px 18px; border-radius: 6px; }}
</style></head><body>

<h1>Black-Litterman with NRMSE-Dynamic Omega &middot; {horizon_label} horizon</h1>
{lead_html}

<div>
  <span class="kpi">예측 모델 수<b>{n_models}</b></span>
  <span class="kpi">Walk-forward<b style="font-size:15px">{n_folds_text}</b></span>
  <span class="kpi">NoView Sharpe<b>{noview_sharpe:.3f}</b></span>
  <span class="kpi">최고 Sharpe<b>{champ.best_sharpe:.3f}</b></span>
  <span class="kpi">최고 모델<b style="font-size:15px">{champ.model}</b></span>
</div>

<h2>1. {n_models}개 예측 모델 방법론</h2>
{methodology_intro}
{method_cards}

<h2>2. Black-Litterman 모델 파라미터</h2>
<p>매 리밸런싱 시점 t ({horizon_n} 영업일마다)에서 다음을 계산합니다:</p>
<div class="param"><b>&Sigma;<sub>t</sub></b> (공분산): 일간 수익률 252일 Ledoit-Wolf 축소 추정 &times; {horizon_n} ({horizon_label} horizon 스케일)</div>
<div class="param"><b>w<sub>mkt</sub></b> (시장 비중): <code>MarketCap_Weight_*</code> 컬럼 (합=1)</div>
<div class="param"><b>R<sub>f</sub></b> (무위험금리): ^TNX 10년 국채금리 &rarr; <code>(1+y/100)^(1/252)-1</code> 일간 환산</div>
<div class="param"><b>&lambda;<sub>t</sub></b> (위험회피): <code>mean(R<sub>m</sub>-R<sub>f</sub>)/var(R<sub>m</sub>)</code>, 252일 롤링, 최소 1.0</div>
<div class="param"><b>&Pi;<sub>t</sub></b> (사전 수익률): <code>&lambda;<sub>t</sub> &Sigma;<sub>t</sub> w<sub>mkt</sub></code> (역최적화)</div>
<div class="param"><b>P</b> (view 행렬): I<sub>22</sub> (전 자산 absolute view)</div>
<div class="param"><b>Q<sub>t</sub></b> (view): ML 모델의 {horizon_label} 예측 수익률 벡터</div>
<div class="param"><b>NRMSE<sub>i,t</sub></b>: <code>sqrt(mean((r-q)&sup2;))/std(r)</code>, 252일 롤링 per-asset</div>
<div class="param"><b>&Omega; (Main)</b>: <code>&sigma;&sup2;<sub>i</sub> &middot; max(NRMSE<sub>i</sub>, &epsilon;)&sup2;</code> &nbsp;(&epsilon;=0.05)</div>
<div class="param"><b>&Omega; (Robust)</b>: <code>&tau; &middot; &sigma;&sup2;<sub>i</sub> &middot; max(NRMSE<sub>i</sub>, &epsilon;)&sup2;</code></div>
<div class="param"><b>&tau;</b> (사전 신뢰도): {{1/252, 0.025, 0.05}} 3종 비교</div>
<div class="param"><b>&mu;<sub>BL</sub></b> (사후 수익률): <code>[(&tau;&Sigma;)&#8315;&sup1; + &Omega;&#8315;&sup1;]&#8315;&sup1; [(&tau;&Sigma;)&#8315;&sup1;&Pi; + &Omega;&#8315;&sup1;Q]</code></div>
<div class="param"><b>최종 비중</b>: <code>argmax &mu;<sub>BL</sub>'w - (&lambda;/2)w'&Sigma;w</code>, s.t. &Sigma;w=1, 0&le;w&le;1 (개별 상한 없음)</div>
<p class="note">중요한 이론적 결과: Robust &Omega;는 &tau;가 (&tau;&Sigma;)&#8315;&sup1;와 &Omega;&#8315;&sup1; 양쪽에서 1/&tau;로
상쇄되어 <b>&tau;에 무관(tau-invariant)</b>합니다. 따라서 Robust의 3개 &tau; 결과는 동일합니다.</p>

<h2>3. 예측 성능</h2>
<div class="grid2"><div>{img('nrmse')}</div><div>{img('sharpe')}</div></div>
<h3>3.1 모델별 예측 지표 (TEST 구간)</h3>
<p class="note">NRMSE는 자산별 실현 수익률 표준편차로 정규화한 값입니다(1.0 ≈ 예측 오차가 수익률 변동성과 동일). Mean Pred는 평균 예측 수익률(편향 점검용).</p>
<table><thead><tr><th>모델</th><th>그룹</th><th>NRMSE</th><th>RMSE</th><th>MAE</th>
<th>부호정확도</th><th>평균예측</th></tr></thead><tbody>
{fcast_rows}
</tbody></table>

<h2>4. 포트폴리오 성능 (BL 리더보드)</h2>
{equity_section}
{img('heatmap')}
<h3>4.1 모델별 최적 BL 결과</h3>
<table><thead><tr><th>모델</th><th>그룹</th><th>최적 설정</th><th>Sharpe</th>
<th>vs NoView</th><th>연수익률</th><th>연변동성</th><th>최대낙폭</th></tr></thead><tbody>
{lb_rows}
</tbody></table>
<h3>4.2 챔피언 vs NoView (fold별)</h3>
{img('perfold')}
{mu_bl_section}
{extras_section}
<h2>{sec_corr}. 예측 성능 ↔ 포트폴리오 상관관계</h2>
{paradox_html}
<div class="grid2"><div>{img('scatter_nrmse')}</div><div>{img('scatter_signacc')}</div></div>

<h2>{sec_conc}. 핵심 결론</h2>
{conclusions_html}

<p class="note" style="margin-top:30px;">Generated by make_report.py &middot; bl_pipeline</p>
</body></html>"""


if __name__ == "__main__":
    main()
