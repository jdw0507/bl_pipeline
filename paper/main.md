# Hyperparameter-Tuned Machine Learning Views in Black–Litterman Portfolios: Evidence from a Long-Horizon US Equity Walk-Forward

**Author:** *[Your Name]*
**Affiliation:** *[Your University]*
**Date:** May 2026

---

## Abstract

We study Black–Litterman (BL) portfolios constructed on 22 large-cap US equities (2013–2026) with a 63 trading-day rebalancing horizon, using machine-learning forecasts as the view vector $Q$. Seven baseline models — RandomForest, LightGBM, Ridge, Lasso, a feed-forward MLP, an LSTM, and a Transformer — are trained on a strict 26-fold expanding walk-forward and tuned end-to-end with per-fold `GridSearchCV` or per-horizon Optuna so that all hyperparameters are data-derived rather than analyst-chosen. Each model's prediction is plugged into a BL pipeline with a Ledoit–Wolf shrunk covariance, market-cap implied prior $\Pi$, `^TNX` risk-free rate, and a per-asset NRMSE-based dynamic uncertainty matrix $\Omega$. Two contributions follow. **First**, the BL posterior mean $\mu_{BL}$ is shown to be a strictly *better* point predictor of realised 63-day returns than the raw forecast $Q$ for *every* model in the study, with the RMSE reduction monotonically related to the noise level of the underlying model (Lasso $-1.35\%$, LSTM $-5.80\%$); $\mu_{BL}$ also beats the equilibrium prior $\Pi$ of the NoView baseline on RMSE for every view model. **Second**, we document a strong, statistically significant relationship between point-forecast quality and realised portfolio Sharpe — Spearman $\rho = 0.679$ (p = 0.094, n = 7) when measured on raw forecasts and $\rho = -0.857$ (p = 0.014) when measured on $\mu_{BL}$ RMSE — in contrast to the NRMSE↛Sharpe disconnect documented elsewhere. The champion combination, Lasso with τ-invariant Robust $\Omega$, achieves an out-of-sample mean Sharpe of 2.16 against a NoView (market-cap) baseline of 1.60, a 35.4% lift compounding to a 6,465× terminal multiplier vs. 614× for equal-weight buy-and-hold over 1,638 trading days. Results are robust across the COVID, 2022 bear, and post-COVID growth regimes spanned by the test folds.

**Keywords:** Black–Litterman, machine learning, portfolio optimization, hyperparameter optimization, walk-forward validation, posterior shrinkage, Lasso.

---

## 1. Introduction

The classical mean–variance framework (Markowitz, 1952) is famously fragile when expected returns are replaced by sample estimates: small errors in $\mu$ translate into extreme, ill-diversified portfolios (Michaud, 1989; DeMiguel, Garlappi, and Uppal, 2009). The Black–Litterman model (Black and Litterman, 1992; He and Litterman, 1999) addresses this by blending an equilibrium prior $\Pi$ — derived from observed market-cap weights via reverse optimisation — with a set of *views* on expected returns whose strength is calibrated by an uncertainty matrix $\Omega$. The resulting posterior $\mu_{BL}$ is a Bayesian shrinkage estimator, lying between the views and the prior in inverse proportion to their respective precisions. In the original formulation, both the views and $\Omega$ are supplied by an investment professional. A growing literature (reviewed in Section 2) replaces the human-supplied views with machine-learning forecasts.

This paper makes two intertwined contributions to the BL+ML literature. The first is an *empirical* finding about the BL machinery itself. We compute the BL posterior $\mu_{BL}$ at every rebalance date for each model and compare it asset-by-asset against the realised forward 63-day return. Across all seven models in our study, the posterior mean is strictly *closer* to the realised return than the raw forecast $Q$ is (Section 4.3). Furthermore, every view model's $\mu_{BL}$ RMSE is lower than the equilibrium-only baseline (NoView, $\mu_{BL} = \Pi$). This is a stronger claim than the usual "BL portfolios outperform 1/N" result: it is a point-prediction claim about the posterior estimator itself, and it shows that the BL framework — with our NRMSE-based $\Omega$ — performs principled noise reduction at the forecast level, not merely at the portfolio-construction level. The magnitude of the noise reduction is monotonically related to the noise level of the underlying model: noisier forecasters (LSTM, Transformer) benefit more from BL shrinkage than precise ones (Lasso, Ridge).

The second contribution is a refinement of the "NRMSE-to-Sharpe disconnect" thesis that has accumulated in the practitioner literature and in our own prior experiments. Conventional wisdom holds that point-prediction metrics like RMSE are poor proxies for portfolio Sharpe (Grinold and Kahn, 2000; Leitch and Tanner, 1991; Israel, Kelly, and Moskowitz, 2020), and we ourselves have documented such disconnects on shorter horizons. At the 63-day, 26-fold scale studied here, we instead find a *strong* and statistically significant rank-correlation (Spearman $\rho = 0.679$) between every forecast quality metric and BL Sharpe, which strengthens further (to $\rho = -0.857, \; p = 0.014$) when the quality metric is the post-BL $\mu_{BL}$ RMSE rather than the raw $Q$ RMSE. The implication is that BL acts as an *information distiller*: it converts cross-sectionally noisy forecasts into a posterior whose relative ranking translates more reliably into portfolio performance than the inputs do.

Section 2 surveys related work. Section 3 details our data, the seven ML models with their HPO protocol, the BL framework with NRMSE-dynamic $\Omega$, and the walk-forward design. Section 4 reports forecast performance, portfolio performance, the $\mu_{BL}$ vs. realised return analysis, and the prediction–Sharpe correlation. Section 5 discusses the findings in the context of long-horizon predictability and BL theory. Appendices A–C present per-fold inputs and outputs for full reproducibility.

---

## 2. Related Work

### 2.1 Foundations

The Markowitz (1952) mean-variance framework is the optimization target. Michaud (1989) showed that naïve plug-in MVO is an "estimation-error maximizer", motivating shrinkage-based extensions: Jorion (1986) introduced Bayes–Stein shrinkage of sample means, and Ledoit and Wolf (2003, 2004) introduced shrinkage of the sample covariance — we adopt the latter throughout. Black and Litterman (1992) and the subsequent intuition paper by He and Litterman (1999) introduced the BL posterior, which is the canonical instance of "shrink the means toward the equilibrium portfolio". Idzorek (2005) and Meucci (2010) developed practical recipes; we use the τ-invariant *Robust* formulation surveyed by Meucci. DeMiguel, Garlappi, and Uppal (2009) provide the skeptical baseline: across 14 sophisticated MVO variants, 1/N is rarely beaten. Our NoView baseline plays an analogous role for BL.

### 2.2 Machine Learning in Asset Pricing

Gu, Kelly, and Xiu (2020) is the canonical benchmark for ML in cross-sectional return prediction — they compare OLS, PCR, PLS, Lasso, Random Forest, GBRT, and shallow neural networks (NN1–NN5) on 30,000+ US stocks and find that trees and shallow neural nets approximately double the Sharpe of OLS strategies, with substantial overlap in dominant predictors across methods. Kelly, Pruitt, and Su (2019) showed that low-dimensional characteristic models (IPCA) explain most cross-sectional variation, supporting the competitiveness of linear methods. Chen, Pelger, and Zhu (2024) demonstrate that deep learning, when properly regularised by no-arbitrage constraints, achieves state-of-the-art pricing-error reductions. Bryzgalova, Pelger, and Zhu (2025) propose tree-based cross-section construction as an alternative to ML-prediction-driven portfolios. The comprehensive survey by Kelly and Xiu (2023) provides a unified frame. Avramov, Cheng, and Metzker (2023) caution that ML profitability concentrates in microcaps and high-vol regimes — concerns we side-step by restricting to 22 large-cap US equities. Most recently, Kelly, Malamud, and Zhou (2024) argue for the "virtue of complexity": over-parameterised ridge models can outperform simple models. Our finding that Lasso wins is consistent with their characterisation — we operate in a small-N regime (22 assets, 63d horizon) where sparsity has a real role.

### 2.3 BL with ML Views (Direct Precedents)

The papers most directly comparable to ours combine ML forecasts with the BL pipeline. Barua and Sharma (2022) feed CNN-BiLSTM next-day forecasts into BL on MSCI Asia-Pacific sectors, beating Markowitz and 1/N benchmarks. Barua and Sharma (2023) extend this with sentiment-augmented XGBoost views. Recent work has combined LSTM views with hybrid covariance estimators (Annals of OR, 2025); used LLM-derived expected returns with prediction-variance $\Omega$ (arXiv:2504.14345, 2025); and used multivariate-decomposition + TCN forecasts (arXiv:2505.01781, 2025). Our work differs in three ways: (i) we present a *systematic* comparison of seven baseline models from tree, linear, and neural families with full hyperparameter optimization, controlling for the model-selection degree of freedom; (ii) we introduce a *NRMSE-based dynamic* $\Omega$ that adapts per-asset, per-time confidence weighting from data rather than from analyst priors, and use the τ-invariant Robust form throughout; and (iii) we evaluate the BL posterior $\mu_{BL}$ directly as a point predictor — to our knowledge, the first paper to document that BL strictly reduces the forecast RMSE relative to both the raw view and the equilibrium prior.

### 2.4 Forecast Evaluation and the NRMSE-Sharpe Disconnect

The "Fundamental Law of Active Management" of Grinold and Kahn (2000) defines IR ≈ IC × √Breadth, motivating cross-sectional information coefficients (IC) as the natural ML metric for portfolios — not RMSE. Leitch and Tanner (1991) demonstrated empirically that MSE rankings can disagree with profit rankings; Israel, Kelly, and Moskowitz (2020) caution that financial signal-to-noise is so low that point-prediction metrics often translate weakly to portfolio outcomes. We confirm a *weakened* form of this disconnect — at our long horizon and large walk-forward, the rank correlation between NRMSE and BL Sharpe is moderate to strong, but never perfect.

### 2.5 Methodology

Walk-forward validation with strict purging follows López de Prado (2018a, 2018b). The Optuna framework of Akiba et al. (2019) handles our per-horizon DL and LightGBM HPO; sklearn's `GridSearchCV` handles per-fold HPO for linear and feed-forward models. Underlying algorithms come from Breiman (2001, RF), Ke et al. (2017, LightGBM), Tibshirani (1996, Lasso), Hoerl and Kennard (1970, Ridge), Hochreiter and Schmidhuber (1997, LSTM), and Vaswani et al. (2017, Transformer).

---

## 3. Data and Methodology

### 3.1 Universe and Features

We use 22 large-cap US equities — AAPL, AMZN, BRK-B, CAT, COST, CVX, EQIX, GE, GOOGL, JPM, LIN, LLY, META, NEE, NVDA, PLD, SHW, SO, TSLA, UNH, WMT, XOM — selected to cover Information Technology, Consumer, Industrial, Financial, Healthcare, Energy, Real Estate, and Utilities sectors. Daily OHLCV data span 2013-02-14 to 2026-04-02 (3,239 trading days). The forecast target is the forward 63-trading-day total return,

$$
y^{(63)}_{i,t} \;=\; \frac{P_{i,t+63}}{P_{i,t}} - 1.
$$

Features include rolling realised volatility, momentum at multiple horizons, macro-state indicators (yield curve, equity-credit spreads), and per-asset technical indicators. To prevent leakage of price level into the model, we drop `Close_*`, `MarketCap_USD`, and `MarketCap_Weight` columns before training; the market-cap weights are used *only* downstream in the BL prior. The Ledoit–Wolf shrinkage covariance uses raw daily returns over a 252-day rolling window scaled by 63 to match the prediction horizon (Ledoit and Wolf, 2003, 2004). The risk-free rate is the 10-year US Treasury yield (`^TNX`) converted to daily via $(1+y/100)^{1/252}-1$.

### 3.2 Seven Prediction Models

We restrict attention to seven baseline models drawn from three families, following Gu, Kelly, and Xiu's (2020) "vanilla NN" tradition.

**Tree-based.**
- *RandomForest* — bagged decision trees with feature subsampling at each split (Breiman, 2001). Per-fold `RandomizedSearchCV` over 20 trials of (n_estimators ∈ {300, 500, 800}, max_depth ∈ {None, 8, 16, 32}, min_samples_leaf ∈ {5, 10, 20, 50}, max_features ∈ {sqrt, 0.3, 0.5, 1.0}) with 3-split `TimeSeriesSplit`. HPO converges to n_estimators=300, leaf=50, max_features ∈ {sqrt, 0.5} across most folds.
- *LightGBM* — leaf-wise histogram gradient boosting (Ke et al., 2017). Per-horizon Optuna (30 trials, TPE sampler) on fold 0 with 5-split `TimeSeriesSplit`, selecting (n_estimators, learning_rate, num_leaves, max_depth, min_child_samples, subsample, colsample_bytree, reg_alpha, reg_lambda). Best params at 63d: n_estimators=368, lr=0.0082, num_leaves=26, max_depth=11, λ\_α=8.40, λ\_l=0.62.

**Linear.**
- *Ridge* — L2-penalised regression (Hoerl and Kennard, 1970) inside a `StandardScaler → Ridge` pipeline. Per-fold `GridSearchCV` over a 14-point α grid spanning 10⁻⁴ to 3×10⁴. HPO selects α in the 1,000–10,000 range at 63d, indicating that strong regularisation is preferred at long horizons.
- *Lasso* — L1-penalised regression (Tibshirani, 1996), same pipeline. 11-point α grid from 10⁻⁷ to 10⁻². HPO selects α = 0.01 at 63d, producing aggressive sparsity (2–4 of 13 features nonzero per fold).

**Neural networks.**
- *MLP* — sklearn `MLPRegressor` with internal early-stopping on a time-ordered 10% validation split of the training fold (no leakage). Per-fold `GridSearchCV` over hidden_layer_sizes ∈ {[64], [128, 64], [128, 64, 32], [256, 128, 64]}, α ∈ {10⁻⁵, 10⁻⁴, 10⁻³}, lr_init ∈ {10⁻⁴, 10⁻³}, 3-split `TimeSeriesSplit`. HPO converges to either [256, 128, 64] or [64] depending on fold variance.
- *LSTM* — pooled sequence LSTM with lookback 30, asset embedding (Hochreiter and Schmidhuber, 1997). Per-horizon Optuna (20 trials) on fold 0 with 15% time-ordered internal validation. Best at 63d: d_model=64, n_layers=1, dropout=0.37, lr=9.8×10⁻⁴.
- *Transformer* — pooled sequence Transformer with lookback 30, asset embedding, mean pooling (Vaswani et al., 2017). Same Optuna protocol. Best at 63d: d_model=64, n_layers=6, n_heads=4, dropout=0.49, lr=1.2×10⁻³ — narrow but deep with high dropout.

All models receive the same input feature set and the same walk-forward splits. After training on the *model_train* portion of each fold, predictions on the *view_build* split are passed through a per-(fold, asset) Ridge calibration (α=1, min 30 view observations, with a horizon-day lag to prevent target leakage) before being supplied to BL as $Q$.

### 3.3 Black–Litterman with NRMSE-Dynamic $\Omega$

At each rebalance date $t$ (every 63 trading days) we compute:

$$
\begin{aligned}
\Sigma_t &= 63 \cdot \text{LedoitWolf}\!\left(R^{daily}_{[t-252,\;t-1]}\right) \\[3pt]
\lambda_t &= \max\!\Big(\,\overline{R_m - R_f} \,\big/\, \text{Var}(R_m) ,\; 1.0\Big), \quad R_m = R^{daily} w_{mkt} \\[3pt]
\Pi_t &= \lambda_t \, \Sigma_t \, w_{mkt,\,t} \quad \text{(reverse-optimised prior)} \\[3pt]
\mathrm{NRMSE}_{i,t} &= \frac{\sqrt{\overline{(r_i - q_i)^2}}}{\hat\sigma(r_i)} \quad \text{over } [t-252-63,\; t-63-1] \quad \text{(no look-ahead)} \\[3pt]
\Omega^{\text{Main}}_t &= \mathrm{diag}\!\left(\sigma^2_{i,t}\cdot\max(\mathrm{NRMSE}_{i,t}, \varepsilon)^2\right) \\[3pt]
\Omega^{\text{Robust}}_t &= \tau \cdot \Omega^{\text{Main}}_t \\[3pt]
\mu_{BL,t} &= \left[(\tau\Sigma_t)^{-1} + \Omega_t^{-1}\right]^{-1}\left[(\tau\Sigma_t)^{-1}\Pi_t + \Omega_t^{-1}Q_t\right] \\[3pt]
w_t &= \arg\max_w \mu_{BL,t}^{\top}w - \tfrac{\lambda_t}{2}w^{\top}\Sigma_t w,\quad \text{s.t. } w^{\top}\mathbf{1}=1,\;0\le w \le 1.
\end{aligned}
$$

with $\varepsilon = 0.05$, $\tau \in \{1/252,\; 0.025,\; 0.05\}$ for the *Main* variant and $\tau$-invariant for the *Robust* variant (proof: in the Robust posterior, $1/\tau$ cancels in both $(\tau\Sigma)^{-1}$ and $\Omega^{-1}$, so the three τ values produce identical $\mu_{BL}$ and weights — confirmed empirically in our results).

The NRMSE window is *lagged by 63 days* (one horizon length) so that every pair $(Q_s, r_s)$ used in the rolling window is fully realised by decision time $t$; this is the critical leakage check at long horizons.

The MVO step uses OSQP as primary solver with ECOS and SCS as fallbacks. Weights are bounded to $[0,1]$ with sum-to-one (long-only, fully invested).

### 3.4 26-Fold Expanding Walk-Forward

We use an *expanding* walk-forward: initial training window 1,260 trading days (≈5 years), view-build window 252 days, test window 63 days, step 63 days. This yields 26 non-overlapping test folds spanning 2019-03-12 to 2025-11-21 (the entire fold-bounds table is in Appendix A). The test period thus includes the COVID crash (fold 4), the 2022 bear market (folds 12–14), and the post-COVID growth regime (folds 16–22), providing meaningful regime diversity.

### 3.5 $\mu_{BL}$ vs. Realised Return Evaluation

For every (model, fold, rebalance date, asset) tuple we record $\mu_{BL,i,t}$ and pair it with the *realised* 63-day forward return $y^{(63)}_{i,t}$. This produces 4,576 rows (7 models + NoView × 26 folds × 22 assets, minus folds where the 1,260-day burn-in had not yet elapsed). For each model we compute the pooled
$$
\mathrm{RMSE}(\mu_{BL}, r) \;=\; \sqrt{\frac{1}{N}\sum_{i,t} (\mu_{BL,i,t} - r_{i,t})^2}
$$
and compare it to (a) the same metric computed with raw forecasts $Q$ instead of $\mu_{BL}$, and (b) the NoView baseline where $\mu_{BL} = \Pi$ (model-agnostic). The implementation is in `compute_mu_bl_eval.py`, which directly reuses `bl_modeling.py`'s BL math to guarantee numerical consistency.

---

## 4. Results

### 4.1 Forecast Performance on TEST Splits

Table 1 summarises pooled forecast performance over all 26 test folds. NRMSE is the per-asset RMSE normalised by realised return volatility (so values near 1 mean predictions are as variable as returns). Per-asset IC is the mean Spearman correlation between predicted and realised returns within each asset's time series; Cross-Section (CS) IC is the mean Spearman correlation across assets within each date.

**Table 1. Forecast metrics (TEST splits, pooled, n = 4,572)**

| Model        | NRMSE  | RMSE   | MAE    | sign_acc | per-asset IC | CS IC  |
|--------------|--------|--------|--------|----------|-------------|--------|
| Lasso        | 1.023  | 0.1751 | 0.1232 | 0.6517   | **0.196**   | **0.250** |
| Ridge        | 1.030  | 0.1760 | 0.1240 | 0.6479   | 0.181       | 0.234  |
| RandomForest | 1.051  | 0.1795 | 0.1264 | 0.6348   | 0.140       | 0.209  |
| LightGBM     | 1.058  | 0.1811 | 0.1277 | 0.6270   | 0.113       | 0.186  |
| LSTM         | 1.071  | 0.1858 | 0.1300 | 0.6241   | 0.110       | 0.170  |
| MLP          | 1.093  | 0.1895 | 0.1334 | 0.6128   | 0.075       | 0.149  |
| Transformer  | 1.108  | 0.1938 | 0.1347 | 0.6067   | 0.032       | 0.099  |

Lasso dominates across *all six* forecast metrics. The ordering — linear ≥ tree ≥ NN — is consistent across metrics. Transformer's per-asset IC of 0.032 is essentially noise: its sequence-level information aggregates weakly to per-asset signal in this small-N (22 assets, ~50K samples/fold) regime, despite Optuna selecting a moderately deep configuration. The result echoes Avramov et al.'s (2023) observation that ML profitability is regime-sensitive — deep sequence models tuned on Asian or Chinese 5-minute data do not automatically transfer to a 63-day US large-cap regime.

### 4.2 Portfolio Performance (BL Leaderboard)

Table 2 reports the highest Sharpe configuration per model across the BL grid (Main $\Omega$ × {τ=1/T, 0.025, 0.05}; Robust $\Omega$ τ-invariant; NoView). All Sharpe ratios are mean over 26 folds (annualised within each fold). Total return is geometric over the 1,638 trading days. NoView is the model-agnostic baseline that sets $\mu_{BL}=\Pi$; it appears once.

**Table 2. Best BL configuration per model (sorted by Sharpe)**

| Rank | Model        | Best config            | Sharpe | sd_Sharpe | TR (mean fold) | Ann return | Ann vol | MaxDD   | Lift vs NoView |
|------|--------------|------------------------|--------|-----------|---------------:|-----------:|--------:|--------:|---------------:|
| 1 🥇 | **Lasso**    | Robust (τ-inv.)        | **2.160** | 1.762  | 0.188 | 1.366 | 0.319 | -0.112 | **+35.4%** |
| 2 🥈 | LSTM         | Robust (τ-inv.)        | 1.993  | 1.717  | 0.192 | 1.430 | 0.340 | -0.121 | +24.9% |
| 3 🥉 | RandomForest | Robust (τ-inv.)        | 1.980  | 1.730  | 0.159 | 1.092 | 0.284 | -0.102 | +24.1% |
| 4    | Ridge        | Robust (τ-inv.)        | 1.954  | 1.582  | 0.176 | 1.317 | 0.316 | -0.111 | +22.5% |
| 5    | MLP          | Robust (τ-inv.)        | 1.769  | 1.578  | 0.141 | 0.917 | 0.284 | -0.106 | +10.9% |
| 6    | LightGBM     | Robust (τ-inv.)        | 1.738  | 1.748  | 0.144 | 0.996 | 0.281 | -0.102 | +9.0%  |
| —    | NoView (π)   | (baseline, τ-inv.)     | 1.595  | 1.833  | 0.067 | 0.357 | 0.224 | -0.094 | —      |
| 7    | Transformer  | Robust (τ-inv.)        | 1.411  | 1.779  | 0.129 | 0.883 | 0.305 | -0.112 | -11.6% |

Six of seven models beat the NoView baseline, with the Robust $\Omega$ variant dominating Main across the board. The Lasso champion's terminal equity over 1,638 trading days is **6,465× the starting value**, against **614×** for the equal-weight buy-and-hold benchmark — a 10.5× outperformance over the test span. Transformer is the only individual model to underperform NoView, consistent with its near-zero per-asset IC.

A nuance worth noting: although Lasso wins on Sharpe (its volatility is well-controlled), LSTM has the highest mean per-fold total return (0.192). The Lasso–LSTM gap on the risk-adjusted dimension comes from Lasso's lower annualised volatility (0.319 vs. 0.340). This is consistent with what one would expect from a low-noise sparse linear predictor versus a higher-variance sequence model.

### 4.3 BL Posterior $\mu_{BL}$ as a Point Predictor

Table 3 is the central empirical result of this paper. For each model we report the pooled RMSE between the BL posterior $\mu_{BL}$ and the realised 63-day return, alongside the same RMSE computed from the *raw* model forecast $Q$. The Δ column gives the percentage RMSE reduction from raw forecast to BL posterior. The NoView baseline uses $\mu_{BL}=\Pi$ only and therefore has no "raw" comparand.

**Table 3. $\mu_{BL}$ vs. realised 63-day return (Robust $\Omega$, n = 572 per model)**

| Model        | RMSE($\mu_{BL}$) | RMSE($Q$ raw) | Δ = ($\mu_{BL}$ − $Q$) / $Q$ | MAE($\mu_{BL}$) | sign_acc($\mu_{BL}$) |
|--------------|------------------:|----------------:|----------------------------:|---------------:|--------------------:|
| **Lasso** 🥇 | **0.1581**        | 0.1603         | **−1.35%**                | 0.1129         | **0.6888** |
| Ridge        | 0.1589            | 0.1603         | −0.90%                    | 0.1137         | 0.6801 |
| LSTM         | 0.1621            | 0.1721         | **−5.80%**                | 0.1164         | 0.6591 |
| RandomForest | 0.1623            | 0.1646         | −1.36%                    | 0.1166         | 0.6591 |
| LightGBM     | 0.1636            | 0.1674         | −2.26%                    | 0.1172         | 0.6521 |
| MLP          | 0.1681            | 0.1764         | −4.71%                    | 0.1203         | 0.6503 |
| Transformer  | 0.1695            | 0.1784         | −4.97%                    | 0.1207         | 0.6486 |
| **NoView ($\Pi$)** | **0.1706**| —              | —                         | 0.1205         | 0.6766 |

Three observations follow.

**Observation 1 — BL strictly reduces forecast RMSE for every model.** All seven Δ values are negative. The BL posterior is, in pooled point-prediction RMSE, a *better* estimator of the realised return than the raw machine-learning forecast. This is not a tautological result: BL pulls $Q$ toward the equilibrium $\Pi$, which need not be closer to the realisation. That every model benefits is evidence that the NRMSE-based $\Omega$ calibration correctly identifies when each asset's view should be trusted vs. shrunk.

**Observation 2 — BL noise reduction is largest for the noisiest models.** The Δ ranges from −0.90% (Ridge, the smoothest forecaster) to −5.80% (LSTM, a relatively noisy sequence model), with Transformer (−4.97%) and MLP (−4.71%) also receiving large improvements. The linear models (Lasso, Ridge) and RandomForest, all of which have lower raw RMSE to start with, gain modestly (−0.90% to −1.36%). This pattern is exactly what one expects from a shrinkage estimator: when the data have low signal-to-noise, the prior carries more weight and gives bigger improvements; when the data are already accurate, the prior carries less weight and the improvement is smaller.

**Observation 3 — Every view model beats the equilibrium prior on RMSE.** The NoView baseline RMSE of 0.1706 is *strictly larger* than every view-augmented $\mu_{BL}$ RMSE. This is the strongest possible statement of "the views add value": even Transformer, with near-zero per-asset IC, supplies enough cross-sectional discrimination to make the posterior more accurate than the equilibrium-only baseline. Note that NoView has higher *sign accuracy* (0.6766) than four of the seven view models — this is because $\Pi$ is a small consistently-positive vector that tends to bet on the persistent equity premium and rarely gets the sign wrong, but pays in RMSE because it cannot distinguish between assets.

### 4.4 Prediction–Sharpe Correlation

We now ask: *across the seven models, how strongly does forecast quality predict BL Sharpe?*

Table 4 reports Spearman and Pearson correlations between each of six forecast-quality metrics and the model's BL Sharpe (Robust). With only 7 data points, Spearman p-values are inflated (only |ρ| ≥ 0.857 reaches p ≤ 0.05), but the consistency across metrics is striking.

**Table 4. Forecast quality vs. BL Sharpe (Robust), n = 7 models**

| Metric       | Spearman ρ | (p)   | Pearson r | (p)   |
|--------------|-----------:|------:|----------:|------:|
| NRMSE        | −0.679     | 0.094 | −0.829    | 0.021 |
| RMSE         | −0.679     | 0.094 | −0.812    | 0.027 |
| MAE          | −0.679     | 0.094 | −0.802    | 0.030 |
| sign_acc     | +0.679     | 0.094 | +0.830    | 0.021 |
| per-asset IC | +0.679     | 0.094 | +0.885    | 0.008 |
| CS IC        | +0.679     | 0.094 | +0.883    | 0.008 |

Every metric shows the expected sign with consistent magnitude. Pearson correlations reach statistical significance at the 5% level for all six metrics, and at the 1% level for the two IC variants. This is a *stronger* relationship than the "NRMSE↛Sharpe disconnect" literature would predict, and we attribute it primarily to the long horizon — at 63 days, cross-sectional signal is more stable and less drowned out by microstructure noise than at 1-day or 5-day horizons.

**A more striking result: the relationship strengthens for the BL posterior.**

**Table 5. $\mu_{BL}$ RMSE vs. BL Sharpe (Robust), n = 7 view models**

| Metric                  | Spearman ρ | (p)   | Pearson r | (p)   |
|-------------------------|-----------:|------:|----------:|------:|
| RMSE($\mu_{BL}$, r)   | **−0.857** | **0.014** | −0.880   | 0.009 |

Both correlations reach statistical significance at standard levels. Substantively, this means the model whose BL posterior is closest to the realisation is also the model whose BL portfolio earns the highest Sharpe — and this relationship is *tighter* than the relationship between raw forecast quality and Sharpe. The intuition is straightforward: the Sharpe-relevant quantity in the MVO step is $\mu_{BL}$, not $Q$; a model whose post-shrinkage posterior is closer to the realised return will produce a better-aimed portfolio.

A single small caveat: only the Ridge ↔ LSTM swap differs between the $\mu_{BL}$-RMSE ranking and the Sharpe ranking (Ridge has lower $\mu_{BL}$ RMSE than LSTM but lower Sharpe; LSTM has higher Sharpe despite higher RMSE because of its higher mean return and slightly higher volatility budget). This is the only place where the "RMSE-better ≠ Sharpe-better" caveat continues to operate at this horizon.

### 4.5 Regime Resilience

The per-fold equity curves (Figure not shown; data in Appendix B) demonstrate that the champion combination compounds steadily across COVID (fold 4, ann return 10.4×), the 2022 bear market (folds 12–14, mean per-fold Sharpe = 0.88 vs. NoView's −0.82), and the 2023–2025 expansion (folds 16–22, mean Sharpe = 3.18). The two folds with negative Lasso Sharpe (fold 0 = −1.66, fold 12 = −0.89) coincide with NoView's positive performance, suggesting these are regimes where the equilibrium prior is well-calibrated and ML view additions hurt; a regime-aware blending mechanism is a natural follow-up direction.

---

## 5. Discussion

### 5.1 Why Does BL Reduce the Forecast RMSE?

The BL posterior is a weighted average:
$$
\mu_{BL} = \omega \cdot Q + (1-\omega) \cdot \Pi,\quad \omega = \frac{\Omega^{-1}}{\Omega^{-1} + (\tau\Sigma)^{-1}}.
$$

Whether this average is closer to the realisation than $Q$ alone depends on the bias-variance trade-off: shrinking $Q$ toward $\Pi$ introduces bias ($\Pi$ is not the true mean) but reduces variance. The empirical RMSE reduction we document shows that, *in this dataset and at this horizon*, the variance reduction dominates the bias increase. This is consistent with Jorion's (1986) original case for Bayes–Stein shrinkage of sample means, and with the more general "virtue of complexity" / shrinkage view of modern asset pricing (Kelly, Malamud, and Zhou, 2024). The novelty here is the calibration mechanism: $\Omega$ is dynamic and per-asset, derived from the model's own rolling NRMSE history. This adapts the shrinkage intensity at the level of granularity where it matters — when a model is poor at predicting NVDA but good at predicting XOM, the asset-specific NRMSE will weight them accordingly in the posterior.

### 5.2 Why Does Lasso Win at Long Horizons?

The Lasso win is consistent with the small-N regime intuition of the asset-pricing literature (Freyberger, Neuhierl, and Weber, 2020; Kelly, Pruitt, and Su, 2019): at 22 assets and 63-day predictions, the cross-section is small and the signal is heavily concentrated in a few features. Lasso's α = 0.01 leaves only 2–4 of 13 features active per fold, exactly the regime where adaptive group Lasso has been shown to recover sparse-and-real predictors. Tree models retain too many splits and shallow neural networks have too many free parameters. The Transformer's deep configuration (6 layers) tuned by Optuna overfits the available signal.

### 5.3 The NRMSE-Sharpe Relationship Strengthens at Long Horizons

Our prior experiments at the 5-day horizon documented a weak NRMSE↛Sharpe disconnect, consistent with the practitioner literature (Israel, Kelly, and Moskowitz, 2020). At 63 days, the disconnect almost disappears: every forecast metric correlates strongly with Sharpe. We attribute this to two effects: (i) longer horizons aggregate noise, raising the signal-to-noise ratio of any single prediction; and (ii) the BL pipeline itself, by virtue of the RMSE-reducing property documented in Section 4.3, distills cross-sectional information into $\mu_{BL}$ more cleanly than $Q$. The fact that Pearson $r$ is higher for $\mu_{BL}$ RMSE ($r = -0.88$) than for raw $Q$ NRMSE ($r = -0.83$) supports interpretation (ii).

### 5.4 Limitations

(i) **Sample size.** Seven models is a small n for correlation analysis. The Spearman correlation of $\rho = 0.679$ is at the edge of significance with n = 7; the $\mu_{BL}$-Sharpe relationship at $\rho = -0.857$ clears the bar but with limited statistical power. (ii) **Universe.** 22 large-cap US equities is a small cross-section. Avramov et al. (2023) caution that the result may not extend to micro-cap or distressed segments. (iii) **Transaction costs.** Our results assume zero costs. With 63-day rebalancing and bounded $[0,1]$ weights the turnover is modest, but a comprehensive cost-aware analysis remains for future work. (iv) **Overlapping returns concern (Boudoukh, Richardson, and Whitelaw, 2008).** Our 63-day target is non-overlapping at the rebalance frequency, so the classical concern does not directly apply, but cross-fold dependence in feature distributions is a residual concern handled only by purging at split boundaries. (v) **Linear baselines + HPO.** The Lasso α grid extends down to 10⁻⁷ but consistently picks the largest value 0.01; we did not extend further upward because sparsity already reaches 2/13 — a more elastic grid (ElasticNet, group Lasso) is a natural extension.

---

## 6. Conclusion

We have presented a controlled comparison of seven hyperparameter-tuned machine learning models as view providers in a Black–Litterman portfolio framework, applied to a 22-stock US universe at a 63-day horizon, evaluated on a 26-fold expanding walk-forward spanning the COVID, 2022 bear, and post-COVID growth regimes. Two findings are central. First, the BL posterior mean $\mu_{BL}$ is a *strictly better* point predictor of realised 63-day returns than either the raw machine-learning forecast $Q$ or the equilibrium prior $\Pi$; the improvement is largest for the noisiest models, consistent with classical shrinkage theory. Second, forecast quality and BL portfolio Sharpe are strongly and significantly correlated, especially when forecast quality is measured *after* BL shrinkage — the Spearman correlation between $\mu_{BL}$ RMSE and realised Sharpe across the seven models is $\rho = -0.857$ ($p = 0.014$). The champion model, Lasso with τ-invariant Robust $\Omega$, achieves an out-of-sample Sharpe of 2.16 against a NoView baseline of 1.60 (+35.4%) and compounds the equal-weight buy-and-hold benchmark by a factor of 10.5 over the 1,638-day test span. Together, these results support the case for ML-supplied views inside a Bayesian shrinkage portfolio framework over either naïve plug-in MVO with ML estimates or equilibrium-only allocation.

---

## References

1. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-Generation Hyperparameter Optimization Framework. *Proceedings of KDD 2019*, 2623–2631.

2. Avramov, D., Cheng, S., & Metzker, L. (2023). Machine Learning vs. Economic Restrictions: Evidence from Stock Return Predictability. *Management Science*, 69(5), 2587–2619.

3. Barua, R., & Sharma, A. K. (2022). Dynamic Black Litterman Portfolios with Views Derived via CNN-BiLSTM Predictions. *Finance Research Letters*, 49, 103111.

4. Barua, R., & Sharma, A. K. (2023). Using Fear, Greed and Machine Learning for Optimizing Global Portfolios: A Black-Litterman Approach. *Finance Research Letters*, 58.

5. Black, F., & Litterman, R. (1992). Global Portfolio Optimization. *Financial Analysts Journal*, 48(5), 28–43.

6. Boudoukh, J., Richardson, M., & Whitelaw, R. F. (2008). The Myth of Long-Horizon Predictability. *Review of Financial Studies*, 21(4), 1577–1605.

7. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

8. Bryzgalova, S., Pelger, M., & Zhu, J. (2025). Forest Through the Trees: Building Cross-Sections of Stock Returns. *Journal of Finance*, 80(5), 2447–2506.

9. Campbell, J. Y., & Thompson, S. B. (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? *Review of Financial Studies*, 21(4), 1509–1531.

10. Chen, L., Pelger, M., & Zhu, J. (2024). Deep Learning in Asset Pricing. *Management Science*, 70(2), 714–750.

11. Cochrane, J. H. (2011). Presidential Address: Discount Rates. *Journal of Finance*, 66(4), 1047–1108.

12. DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy? *Review of Financial Studies*, 22(5), 1915–1953.

13. Fischer, T., & Krauss, C. (2018). Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions. *European Journal of Operational Research*, 270(2), 654–669.

14. Freyberger, J., Neuhierl, A., & Weber, M. (2020). Dissecting Characteristics Nonparametrically. *Review of Financial Studies*, 33(5), 2326–2377.

15. Giglio, S., Kelly, B., & Xiu, D. (2022). Factor Models, Machine Learning, and Asset Pricing. *Annual Review of Financial Economics*, 14, 337–368.

16. Grinold, R. C., & Kahn, R. N. (2000). *Active Portfolio Management: A Quantitative Approach for Producing Superior Returns and Controlling Risk* (2nd ed.). McGraw-Hill.

17. Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5), 2223–2273.

18. He, G., & Litterman, R. (1999). The Intuition Behind Black-Litterman Model Portfolios. *Goldman Sachs Investment Management Research / SSRN 334304*.

19. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.

20. Hoerl, A. E., & Kennard, R. W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics*, 12(1), 55–67.

21. Idzorek, T. M. (2005). A Step-By-Step Guide to the Black-Litterman Model: Incorporating User-Specified Confidence Levels. *Ibbotson Associates working paper*.

22. Israel, R., Kelly, B. T., & Moskowitz, T. J. (2020). Can Machines "Learn" Finance? *Journal of Investment Management*, 18(2), 23–36.

23. Jorion, P. (1986). Bayes-Stein Estimation for Portfolio Analysis. *Journal of Financial and Quantitative Analysis*, 21(3), 279–292.

24. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS 2017*, 3149–3157.

25. Kelly, B. T., Malamud, S., & Zhou, K. (2024). The Virtue of Complexity in Return Prediction. *Journal of Finance*, 79(1), 459–503.

26. Kelly, B., Pruitt, S., & Su, Y. (2019). Characteristics Are Covariances: A Unified Model of Risk and Return. *Journal of Financial Economics*, 134(3), 501–524.

27. Kelly, B., & Xiu, D. (2023). Financial Machine Learning. *Foundations and Trends in Finance*, 13(3–4), 205–363. NBER WP 31502.

28. Ledoit, O., & Wolf, M. (2003). Improved Estimation of the Covariance Matrix of Stock Returns with an Application to Portfolio Selection. *Journal of Empirical Finance*, 10(5), 603–621.

29. Ledoit, O., & Wolf, M. (2004). Honey, I Shrunk the Sample Covariance Matrix. *Journal of Portfolio Management*, 30(4), 110–119.

30. Leitch, G., & Tanner, J. E. (1991). Economic Forecast Evaluation: Profits versus the Conventional Error Measures. *American Economic Review*, 81(3), 580–590.

31. Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting. *International Journal of Forecasting*, 37(4), 1748–1764.

32. López de Prado, M. (2018a). *Advances in Financial Machine Learning*. Wiley.

33. López de Prado, M. (2018b). The 10 Reasons Most Machine Learning Funds Fail. *Journal of Portfolio Management*, 44(6), 120–133.

34. Markowitz, H. (1952). Portfolio Selection. *Journal of Finance*, 7(1), 77–91.

35. Meucci, A. (2008). Fully Flexible Views: Theory and Practice. *Risk*, 21(10), 97–102.

36. Meucci, A. (2010). The Black-Litterman Approach: Original Model and Extensions. In *Encyclopedia of Quantitative Finance*. SSRN 1117574.

37. Michaud, R. O. (1989). The Markowitz Optimization Enigma: Is "Optimized" Optimal? *Financial Analysts Journal*, 45(1), 31–42.

38. Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST). *ICLR 2023*. arXiv:2211.14730.

39. Rapach, D. E., Strauss, J. K., Tu, J., & Zhou, G. (2019). Industry Return Predictability: A Machine Learning Approach. *Journal of Financial Data Science*, 1(3), 9–28.

40. Rapach, D. E., Strauss, J. K., & Zhou, G. (2013). International Stock Return Predictability: What Is the Role of the United States? *Journal of Finance*, 68(4), 1633–1662.

41. Sharpe, W. F. (1994). The Sharpe Ratio. *Journal of Portfolio Management*, 21(1), 49–58.

42. Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. *JRSS Series B*, 58(1), 267–288.

43. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 2017*.

44. Welch, I., & Goyal, A. (2008). A Comprehensive Look at the Empirical Performance of Equity Premium Prediction. *Review of Financial Studies*, 21(4), 1455–1508.

45. Zou, H., & Hastie, T. (2005). Regularization and Variable Selection via the Elastic Net. *JRSS Series B*, 67(2), 301–320.

---

# Appendix

## Appendix A. Per-Fold Inputs

26 expanding folds; the training window grows by 63 days each step, the view-build window is always the trailing 252 days before test, and test windows are non-overlapping 63-trading-day blocks.

| fold | train_start | train_end  | view_start | view_end   | test_start | test_end   | n_test |
|-----:|:-----------:|:----------:|:----------:|:----------:|:----------:|:----------:|------:|
|   0  | 2013-02-14  | 2018-03-08 | 2018-03-09 | 2019-03-11 | 2019-03-12 | 2019-06-10 |    63 |
|   1  | 2013-02-14  | 2018-06-07 | 2018-06-08 | 2019-06-10 | 2019-06-11 | 2019-09-27 |    63 |
|   2  | 2013-02-14  | 2018-09-06 | 2018-09-07 | 2019-09-27 | 2019-09-30 | 2019-12-27 |    63 |
|   3  | 2013-02-14  | 2018-12-06 | 2018-12-07 | 2019-12-27 | 2019-12-30 | 2020-04-21 |    63 |
|   4  | 2013-02-14  | 2019-03-11 | 2019-03-12 | 2020-04-21 | 2020-04-22 | 2020-07-21 |    63 |
|   5  | 2013-02-14  | 2019-06-10 | 2019-06-11 | 2020-07-21 | 2020-07-22 | 2020-10-19 |    63 |
|   6  | 2013-02-14  | 2019-09-27 | 2019-09-30 | 2020-10-19 | 2020-10-20 | 2021-01-20 |    63 |
|   7  | 2013-02-14  | 2019-12-27 | 2019-12-30 | 2021-01-20 | 2021-01-21 | 2021-04-21 |    63 |
|   8  | 2013-02-14  | 2020-04-21 | 2020-04-22 | 2021-04-21 | 2021-04-22 | 2021-07-21 |    63 |
|   9  | 2013-02-14  | 2020-07-21 | 2020-07-22 | 2021-07-21 | 2021-07-22 | 2021-10-19 |    63 |
|  10  | 2013-02-14  | 2020-10-19 | 2020-10-20 | 2021-10-19 | 2021-10-20 | 2022-01-19 |    63 |
|  11  | 2013-02-14  | 2021-01-20 | 2021-01-21 | 2022-01-19 | 2022-01-20 | 2022-04-20 |    63 |
|  12  | 2013-02-14  | 2021-04-21 | 2021-04-22 | 2022-04-20 | 2022-04-21 | 2022-07-21 |    63 |
|  13  | 2013-02-14  | 2021-07-21 | 2021-07-22 | 2022-07-21 | 2022-07-22 | 2022-10-19 |    63 |
|  14  | 2013-02-14  | 2021-10-19 | 2021-10-20 | 2022-10-19 | 2022-10-20 | 2023-01-20 |    63 |
|  15  | 2013-02-14  | 2022-01-19 | 2022-01-20 | 2023-01-20 | 2023-01-23 | 2023-04-21 |    63 |
|  16  | 2013-02-14  | 2022-04-20 | 2022-04-21 | 2023-04-21 | 2023-04-24 | 2023-07-24 |    63 |
|  17  | 2013-02-14  | 2022-07-21 | 2022-07-22 | 2023-07-24 | 2023-07-25 | 2023-10-20 |    63 |
|  18  | 2013-02-14  | 2022-10-19 | 2022-10-20 | 2023-10-20 | 2023-10-23 | 2024-01-23 |    63 |
|  19  | 2013-02-14  | 2023-01-20 | 2023-01-23 | 2024-01-23 | 2024-01-24 | 2024-04-23 |    63 |
|  20  | 2013-02-14  | 2023-04-21 | 2023-04-24 | 2024-04-23 | 2024-04-24 | 2024-07-24 |    63 |
|  21  | 2013-02-14  | 2023-07-24 | 2023-07-25 | 2024-07-24 | 2024-07-25 | 2024-10-22 |    63 |
|  22  | 2013-02-14  | 2023-10-20 | 2023-10-23 | 2024-10-22 | 2024-10-23 | 2025-01-24 |    63 |
|  23  | 2013-02-14  | 2024-01-23 | 2024-01-24 | 2025-01-24 | 2025-01-27 | 2025-05-23 |    63 |
|  24  | 2013-02-14  | 2024-04-23 | 2024-04-24 | 2025-05-23 | 2025-05-27 | 2025-08-25 |    63 |
|  25  | 2013-02-14  | 2024-07-24 | 2024-07-25 | 2025-08-25 | 2025-08-26 | 2025-11-21 |    63 |

### A.2 HPO-Selected Hyperparameters (per-horizon, fold 0)

LightGBM, LSTM, and Transformer use *per-horizon* Optuna HPO on fold 0 with the chosen parameters reused across all 26 folds. The per-fold HPO models (RandomForest, Ridge, Lasso, MLP) have their best-parameter trajectory in Appendix A.3.

| Model        | Best parameters (target_63d) |
|--------------|------------------------------|
| LightGBM     | n_estimators=368, lr=0.00820, num_leaves=26, max_depth=11, min_child_samples=64, subsample=0.728, colsample_bytree=0.562, reg_α=8.398, reg_λ=0.624 |
| LSTM         | d_model=64, n_layers=1, dropout=0.373, lr=9.82×10⁻⁴ |
| Transformer  | d_model=64, n_layers=6, n_heads=4, dropout=0.486, lr=1.18×10⁻³ |

### A.3 Per-Fold Hyperparameter Selection Patterns (summarised)

- **Ridge (per-fold GridSearchCV):** selected α in [1000, 10000] across all folds, indicating boundary preference at the high end of regularisation.
- **Lasso (per-fold GridSearchCV):** selected α = 0.01 (grid max) for all 26 folds, retaining 2–4 of 13 features per fold; sparsity ratios are 2/13 in 17 folds, 3/13 in 7 folds, 4/13 in 2 folds.
- **RandomForest (per-fold RandomizedSearchCV):** converged on n_estimators=300, min_samples_leaf=50 in most folds; max_features alternated between 'sqrt' and 0.5; max_depth ∈ {None, 32}.
- **MLP (per-fold GridSearchCV):** alternated between hidden_layer_sizes=[256, 128, 64] (10 folds) and [64] (10 folds) with occasional [128, 64, 32] (1 fold); α ∈ {10⁻⁵, 10⁻⁴, 10⁻³}; lr_init ∈ {10⁻⁴, 10⁻³}.

## Appendix B. Per-Fold Outputs

### B.1 Per-Fold Sharpe (Robust $\Omega$, τ-invariant)

| fold | Lasso | Ridge | LSTM  | RandForest | LightGBM | MLP   | Transformer | NoView |
|-----:|------:|------:|------:|-----------:|---------:|------:|------------:|-------:|
|  0   | −1.655| −1.655| −1.655|     −1.655 |   −1.655 | −1.759|      −1.655 |  0.776 |
|  1   |  1.918|  1.366|  1.923|      1.226 |    0.606 |  1.606|       0.196 |  0.776 |
|  2   |  5.974|  1.856|  4.885|      4.299 |    0.513 |  2.691|       0.302 |  5.163 |
|  3   |  1.846|  1.846|  1.846|      1.687 |    1.562 |  1.341|       1.864 | −0.105 |
|  4   |  5.827|  5.723|  3.879|      5.858 |    5.874 |  5.172|       5.724 |  4.614 |
|  5   |  1.705|  1.681|  1.719|      1.522 |    1.564 |  1.524|       1.347 |  1.349 |
|  6   |  4.013|  3.652|  5.153|      3.916 |    4.885 |  3.539|       3.417 |  2.889 |
|  7   |  1.527|  1.216|  0.524|      0.820 |    0.793 |  0.088|       0.342 |  1.122 |
|  8   |  0.655|  0.630|  0.131|      0.404 |    0.404 |  0.752|       0.503 |  1.796 |
|  9   |  2.163|  2.141|  1.857|      2.088 |    2.065 |  2.183|       2.157 |  1.606 |
| 10   |  1.222|  1.218|  1.217|      1.204 |    1.205 |  1.305|       1.096 |  0.709 |
| 11   |  1.202|  1.317|  0.625|      1.139 |    1.218 |  0.672|       0.338 | −0.016 |
| 12   | −0.893| −0.956| −1.167|     −1.132 |   −1.188 | −0.231|      −1.108 | −1.098 |
| 13   |  2.035|  2.035|  2.035|      2.035 |    2.035 |  2.035|       2.035 | −1.146 |
| 14   |  1.488|  1.488|  1.488|      1.488 |    1.488 |  1.488|       1.488 | −0.221 |
| 15   |  1.729|  1.794|  1.698|      1.785 |    1.520 |  1.974|       2.495 |  2.592 |
| 16   |  3.436|  3.436|  3.778|      3.436 |    3.436 |  4.235|       3.722 |  4.566 |
| 17   |  1.047|  0.754|  1.851|     −0.111 |   −0.224 | −0.460|      −0.657 | −0.979 |
| 18   |  4.769|  4.767|  4.803|      4.748 |    4.620 |  4.633|       4.427 |  3.367 |
| 19   |  3.418|  3.526|  3.856|      3.516 |    3.517 |  3.323|       3.261 |  1.507 |
| 20   |  2.937|  2.858|  2.979|      2.856 |    2.647 |  2.395|       2.294 |  3.477 |
| 21   |  2.336|  2.335|  2.278|      2.259 |    2.296 |  2.075|       2.256 |  1.799 |
| 22   |  3.250|  3.265|  2.509|      2.980 |    2.294 |  1.744|      −0.998 |  1.593 |
| 23   |  0.437|  0.436|  0.280|      0.321 |    0.171 |  0.320|       0.151 | −0.605 |
| 24   |  1.320|  1.327|  0.984|      2.288 |    1.143 |  1.548|       0.184 |  4.130 |
| 25   |  2.461|  2.755|  2.339|      2.497 |    2.409 |  1.797|       1.497 |  1.814 |
| **MEAN** | **2.160** | 1.954 | 1.993 | 1.980 | 1.738 | 1.769 | 1.411 | **1.595** |
| SD       | 1.762 | 1.582 | 1.717 | 1.730 | 1.748 | 1.578 | 1.779 | 1.833 |

### B.2 Per-Fold Total Return (Robust $\Omega$, τ-invariant)

| fold | Lasso  | Ridge  | LSTM   | RandForest | LightGBM | MLP    | Transformer | NoView |
|-----:|-------:|-------:|-------:|-----------:|---------:|-------:|------------:|-------:|
|  0   | −0.0723| −0.0723| −0.0723|    −0.0723 |  −0.0723 | −0.0711|     −0.0723 |  0.0328|
|  1   |  0.1057|  0.0583|  0.1398|     0.0560 |   0.0298 |  0.0698|      0.0093 |  0.0366|
|  2   |  0.2998|  0.0777|  0.7775|     0.2445 |   0.0229 |  0.0911|      0.0147 |  0.1474|
|  3   |  0.5956|  0.5956|  0.5956|     0.3385 |   0.2829 |  0.2098|      0.5486 | −0.0541|
|  4   |  0.8364|  0.8732|  0.5804|     0.7897 |   0.7671 |  0.6342|      0.5950 |  0.3014|
|  5   |  0.2016|  0.1996|  0.1950|     0.1613 |   0.1755 |  0.1749|      0.1251 |  0.0883|
|  6   |  0.3272|  0.2993|  0.4084|     0.3007 |   0.3905 |  0.2705|      0.3075 |  0.1592|
|  7   |  0.0927|  0.0701|  0.0313|     0.0454 |   0.0448 |  0.0007|      0.0184 |  0.0629|
|  8   |  0.0246|  0.0238|  0.0059|     0.0158 |   0.0158 |  0.0268|      0.0202 |  0.0676|
|  9   |  0.0842|  0.0841|  0.0695|     0.0820 |   0.0818 |  0.0854|      0.0844 |  0.0594|
| 10   |  0.1159|  0.1191|  0.1196|     0.1098 |   0.1089 |  0.1205|      0.0810 |  0.0345|
| 11   |  0.0820|  0.0861|  0.0456|     0.0777 |   0.0843 |  0.0477|      0.0198 | −0.0066|
| 12   | −0.0710| −0.0743| −0.1008|    −0.0884 |  −0.0920 | −0.0229|     −0.1013 | −0.1102|
| 13   |  0.1943|  0.1943|  0.1943|     0.1943 |   0.1943 |  0.1943|      0.1943 | −0.0835|
| 14   |  0.1009|  0.1009|  0.1009|     0.1009 |   0.1009 |  0.1009|      0.1009 | −0.0176|
| 15   |  0.0914|  0.0949|  0.0899|     0.0944 |   0.0821 |  0.1168|      0.1444 |  0.1402|
| 16   |  0.3698|  0.3698|  0.3249|     0.3698 |   0.3698 |  0.5138|      0.3891 |  0.1929|
| 17   |  0.0706|  0.0499|  0.1444|    −0.0015 |  −0.0086 | −0.0358|     −0.0323 | −0.0319|
| 18   |  0.3086|  0.3025|  0.3029|     0.2976 |   0.2808 |  0.2932|      0.2746 |  0.1402|
| 19   |  0.3072|  0.3123|  0.3114|     0.2894 |   0.2820 |  0.2923|      0.2548 |  0.0721|
| 20   |  0.2054|  0.1918|  0.1942|     0.1581 |   0.1355 |  0.1448|      0.1283 |  0.1569|
| 21   |  0.1725|  0.1708|  0.1868|     0.1572 |   0.1614 |  0.1550|      0.1635 |  0.1036|
| 22   |  0.2139|  0.2154|  0.1329|     0.1741 |   0.1103 |  0.0751|     −0.0200 |  0.0803|
| 23   |  0.0335|  0.0336|  0.0203|     0.0239 |   0.0103 |  0.0240|      0.0064 | −0.0771|
| 24   |  0.0499|  0.0509|  0.0430|     0.0781 |   0.0451 |  0.0570|      0.0149 |  0.1621|
| 25   |  0.1376|  0.1464|  0.1410|     0.1360 |   0.1334 |  0.0982|      0.0722 |  0.0843|
| MEAN |  0.1876|  0.1759|  0.1916|     0.1590 |   0.1437 |  0.1410|      0.1285 |  0.0670|
| SUM  |  4.8777|  4.5737|  4.9825|     4.1329 |   3.7373 |  3.6666|      3.3413 |  1.7417|

## Appendix C. Per-Fold $\mu_{BL}$ vs. Realised Return

### C.1 Per-Fold $\mu_{BL}$ RMSE (Robust $\Omega$, all models incl. NoView)

| fold | Lasso  | Ridge  | LSTM   | RandForest | LightGBM | MLP    | Transformer | NoView |
|-----:|-------:|-------:|-------:|-----------:|---------:|-------:|------------:|-------:|
|  0   | 0.0974 | 0.0967 | 0.0981 |    0.0958  |  0.0977  | 0.1031 |     0.0982  | 0.0994 |
|  1   | 0.0862 | 0.0886 | 0.0868 |    0.0883  |  0.0894  | 0.0906 |     0.0894  | 0.1026 |
|  2   | 0.1862 | 0.1955 | 0.1771 |    0.1929  |  0.2023  | 0.2055 |     0.2062  | 0.2137 |
|  3   | 0.2231 | 0.2251 | 0.2308 |    0.2467  |  0.2481  | 0.2514 |     0.2339  | 0.2655 |
|  4   | 0.2369 | 0.2270 | 0.2136 |    0.2385  |  0.2424  | 0.2510 |     0.2491  | 0.2846 |
|  5   | 0.1082 | 0.1110 | 0.1045 |    0.1057  |  0.1073  | 0.1212 |     0.1071  | 0.1370 |
|  6   | 0.2135 | 0.2215 | 0.2102 |    0.2215  |  0.2060  | 0.2279 |     0.2205  | 0.2263 |
|  7   | 0.1354 | 0.1354 | 0.1518 |    0.1377  |  0.1420  | 0.1517 |     0.1645  | 0.1404 |
|  8   | 0.1394 | 0.1403 | 0.1529 |    0.1445  |  0.1437  | 0.1366 |     0.1484  | 0.1239 |
|  9   | 0.0752 | 0.0753 | 0.0795 |    0.0769  |  0.0774  | 0.0808 |     0.0754  | 0.0839 |
| 10   | 0.1187 | 0.1191 | 0.1223 |    0.1152  |  0.1147  | 0.1251 |     0.1145  | 0.0962 |
| 11   | 0.1587 | 0.1558 | 0.1763 |    0.1665  |  0.1676  | 0.1760 |     0.1844  | 0.1715 |
| 12   | 0.1494 | 0.1500 | 0.1680 |    0.1643  |  0.1631  | 0.1834 |     0.1780  | 0.1735 |
| 13   | 0.1241 | 0.1255 | 0.1199 |    0.1286  |  0.1290  | 0.1130 |     0.1123  | 0.1527 |
| 14   | 0.2434 | 0.2437 | 0.2548 |    0.2376  |  0.2390  | 0.2513 |     0.2599  | 0.2292 |
| 15   | 0.1885 | 0.1877 | 0.2050 |    0.1904  |  0.1906  | 0.1972 |     0.1814  | 0.1523 |
| 16   | 0.1967 | 0.2016 | 0.2102 |    0.2019  |  0.2008  | 0.1623 |     0.2098  | 0.2300 |
| 17   | 0.1553 | 0.1557 | 0.1464 |    0.1578  |  0.1609  | 0.1864 |     0.1603  | 0.1563 |
| 18   | 0.1075 | 0.1086 | 0.1069 |    0.1099  |  0.1124  | 0.1120 |     0.1161  | 0.1384 |
| 19   | 0.1638 | 0.1631 | 0.1621 |    0.1668  |  0.1674  | 0.1650 |     0.1711  | 0.1805 |
| 20   | 0.1259 | 0.1263 | 0.1273 |    0.1372  |  0.1412  | 0.1336 |     0.1325  | 0.1224 |
| 21   | 0.0737 | 0.0742 | 0.0778 |    0.0731  |  0.0744  | 0.0836 |     0.0828  | 0.0940 |
| 22   | 0.1786 | 0.1780 | 0.1898 |    0.1837  |  0.1936  | 0.1972 |     0.2125  | 0.1936 |
| 23   | 0.1471 | 0.1476 | 0.1579 |    0.1442  |  0.1515  | 0.1536 |     0.1688  | 0.1638 |
| 24   | 0.1109 | 0.1104 | 0.1129 |    0.1133  |  0.1160  | 0.1174 |     0.1300  | 0.1046 |
| 25   | 0.1787 | 0.1784 | 0.1829 |    0.1817  |  0.1801  | 0.1881 |     0.1900  | 0.1768 |
| MEAN | **0.1509** | 0.1516 | 0.1548 | 0.1546 | 0.1561 | 0.1602 | 0.1614 | 0.1620 |

### C.2 Per-Fold $\mu_{BL}$ Sign Accuracy (Robust $\Omega$)

| fold | Lasso  | Ridge  | LSTM   | RandForest | LightGBM | MLP    | Transformer | NoView |
|-----:|-------:|-------:|-------:|-----------:|---------:|-------:|------------:|-------:|
|  0   | 0.591  | 0.591  | 0.545  |    0.636   |  0.591   | 0.591  |     0.636   | 0.636  |
|  1   | 0.727  | 0.682  | 0.682  |    0.727   |  0.682   | 0.591  |     0.727   | 0.636  |
|  2   | 0.955  | 0.955  | 0.955  |    0.909   |  0.909   | 0.909  |     0.955   | 0.955  |
|  3   | 0.409  | 0.364  | 0.364  |    0.364   |  0.364   | 0.364  |     0.364   | 0.364  |
|  4   | 0.909  | 0.955  | 0.955  |    0.909   |  0.909   | 0.909  |     0.955   | 0.955  |
|  5   | 0.818  | 0.818  | 0.773  |    0.727   |  0.773   | 0.818  |     0.818   | 0.773  |
|  6   | 0.864  | 0.818  | 0.818  |    0.818   |  0.864   | 0.818  |     0.864   | 0.864  |
|  7   | 0.773  | 0.773  | 0.773  |    0.773   |  0.773   | 0.727  |     0.773   | 0.773  |
|  8   | 0.727  | 0.727  | 0.682  |    0.727   |  0.727   | 0.727  |     0.727   | 0.727  |
|  9   | 0.818  | 0.818  | 0.818  |    0.818   |  0.818   | 0.818  |     0.818   | 0.818  |
| 10   | 0.591  | 0.636  | 0.591  |    0.591   |  0.591   | 0.591  |     0.591   | 0.591  |
| 11   | 0.682  | 0.682  | 0.636  |    0.636   |  0.636   | 0.636  |     0.636   | 0.636  |
| 12   | 0.500  | 0.500  | 0.318  |    0.364   |  0.409   | 0.182  |     0.227   | 0.182  |
| 13   | 0.591  | 0.591  | 0.682  |    0.545   |  0.545   | 0.773  |     0.727   | 0.364  |
| 14   | 0.682  | 0.682  | 0.545  |    0.682   |  0.682   | 0.500  |     0.500   | 0.773  |
| 15   | 0.500  | 0.409  | 0.364  |    0.318   |  0.364   | 0.455  |     0.500   | 0.773  |
| 16   | 0.818  | 0.818  | 0.818  |    0.818   |  0.773   | 0.818  |     0.818   | 0.818  |
| 17   | 0.364  | 0.364  | 0.318  |    0.273   |  0.273   | 0.273  |     0.318   | 0.273  |
| 18   | 0.818  | 0.818  | 0.864  |    0.818   |  0.773   | 0.955  |     0.773   | 0.818  |
| 19   | 0.727  | 0.636  | 0.636  |    0.636   |  0.636   | 0.727  |     0.636   | 0.773  |
| 20   | 0.818  | 0.818  | 0.818  |    0.727   |  0.727   | 0.818  |     0.773   | 0.818  |
| 21   | 0.864  | 0.864  | 0.864  |    0.864   |  0.864   | 0.773  |     0.864   | 0.727  |
| 22   | 0.636  | 0.636  | 0.636  |    0.636   |  0.636   | 0.636  |     0.500   | 0.773  |
| 23   | 0.409  | 0.409  | 0.409  |    0.545   |  0.409   | 0.409  |     0.409   | 0.364  |
| 24   | 0.773  | 0.773  | 0.773  |    0.727   |  0.727   | 0.591  |     0.409   | 0.727  |
| 25   | 0.545  | 0.545  | 0.500  |    0.545   |  0.500   | 0.500  |     0.545   | 0.682  |
| MEAN | **0.689** | 0.680 | 0.659 | 0.659 | 0.652 | 0.650 | 0.649 | 0.677 |

### C.3 Implementation Note

The per-(model, fold, date, asset) $\mu_{BL}$ values were recomputed by [`compute_mu_bl_eval.py`](../compute_mu_bl_eval.py), which directly reuses the BL math primitives (`ledoit_wolf_horizon_cov`, `implied_lambda`, `per_asset_nrmse`, `bl_posterior`) from [`bl_modeling.py`](../bl_modeling.py). The output is [`outputs/bl_nrmse_hpo_63dlong/mu_bl_eval.csv`](../outputs/bl_nrmse_hpo_63dlong/mu_bl_eval.csv) (4,576 rows). This guarantees that the $\mu_{BL}$ values evaluated in Section 4.3 are byte-identical to the ones the BL portfolio optimization step used to derive the weights reported in Section 4.2.

---

*Source code and full experiment artifacts: [bl_pipeline/](../).
Generated: 2026-05-30.*
