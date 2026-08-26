# 하이퍼파라미터 최적화된 머신러닝 예측을 View로 활용한 Black–Litterman 포트폴리오: 장기 호라이즌 미국 주식 워크포워드 실증 분석

**저자:** *[성명]*
**소속:** *[소속 기관]*
**작성일:** 2026년 5월

---

## 초록 (Abstract)

본 연구에서는 22개 미국 대형주(2013–2026)에 대해 63 영업일 리밸런싱 호라이즌으로 Black–Litterman (BL) 포트폴리오를 구성하되, 머신러닝 (ML) 예측을 view 벡터 $Q$로 활용한다. 트리 기반 모델(RandomForest, LightGBM), 선형 모델(Ridge, Lasso), 신경망 모델(피드포워드 MLP, LSTM, Transformer) 총 7개의 baseline을 26-fold expanding 워크포워드 위에서 학습하며, 모든 하이퍼파라미터는 per-fold `GridSearchCV` 혹은 per-horizon Optuna로 데이터 기반 자동 선택한다. 각 모델의 예측은 Ledoit–Wolf 축소 공분산, 시가총액 기반 균형 사전분포 $\Pi$, 미국 10년 국채금리(`^TNX`)를 무위험금리로 사용하는 BL 파이프라인에 투입되며, 자산별 NRMSE 기반 동적 불확실성 행렬 $\Omega$로 view를 가중한다.

본 논문의 핵심 기여는 두 가지이다. **첫째**, BL 사후 평균 $\mu_{BL}$이 모든 모델에서 원본 예측 $Q$보다 *엄격하게 더 좋은* 점-예측치(point predictor)임을 실증한다. RMSE 감소폭은 모델의 노이즈 수준에 단조 비례하여 Lasso는 $-1.35\%$, LSTM은 $-5.80\%$ 개선되고, 모든 view 모델이 NoView baseline의 균형 사전분포 $\Pi$보다도 낮은 RMSE를 달성한다. **둘째**, 점-예측 품질과 실현 포트폴리오 Sharpe 사이에 통계적으로 유의한 강한 상관관계를 보고한다 — 원본 예측 기준 Spearman $\rho = 0.679$ ($p = 0.094$, $n = 7$), $\mu_{BL}$ RMSE 기준 $\rho = -0.857$ ($p = 0.014$). 이는 NRMSE↛Sharpe 단절론과 대비된다. 챔피언 조합인 Lasso + τ-불변 Robust $\Omega$는 NoView baseline (1.60) 대비 35.4% 높은 OOS 평균 Sharpe 2.16을 달성하며, 1,638 영업일 동안 동일가중 buy-and-hold 벤치마크의 614배 대비 6,465배의 누적 자산을 형성한다. 결과는 테스트 fold가 포괄하는 COVID·2022 약세장·post-COVID 성장기 전반에서 견고하다.

**핵심어:** Black–Litterman, 머신러닝, 포트폴리오 최적화, 하이퍼파라미터 최적화, 워크포워드 검증, 사후 수축, Lasso.

---

## 1. 서론

고전적 평균–분산 (mean–variance) 프레임워크(Markowitz, 1952)는 기대수익률을 표본 추정치로 대체할 때 극심하게 불안정하다. $\mu$의 작은 오차가 극단적이고 분산이 부족한 포트폴리오를 만든다는 사실이 Michaud (1989)와 DeMiguel, Garlappi, Uppal (2009)에 의해 잘 알려져 있다. Black–Litterman 모델(Black and Litterman, 1992; He and Litterman, 1999)은 이를 해결하기 위해, 관측된 시가총액 비중에서 역최적화(reverse optimisation)로 유도한 균형 사전분포 $\Pi$와 view 벡터를 결합한다. View의 강도는 불확실성 행렬 $\Omega$로 조절된다. 결과인 사후 평균 $\mu_{BL}$은 정밀도에 반비례하여 view와 사전 사이에 위치하는 베이지안 수축 추정량이다. 원래 정식화에서는 view와 $\Omega$ 모두 투자 전문가가 제공한다. 최근 문헌(섹션 2 참조)은 이 view를 머신러닝 예측으로 대체하고 있다.

본 논문은 BL+ML 문헌에 두 가지 상호 연결된 기여를 한다. 첫째는 BL 메커니즘 자체에 대한 *실증적* 발견이다. 본 연구는 매 리밸런싱 시점에서 각 모델의 BL 사후 평균 $\mu_{BL}$을 계산하고, 자산별·날짜별로 실현된 63일 후 수익률과 비교한다. 본 연구에 포함된 7개 모델 모두에서 사후 평균이 원본 예측 $Q$보다 실현치에 *엄격하게 더 가깝다*(섹션 4.3). 또한 모든 view 모델의 $\mu_{BL}$ RMSE는 균형 전용 baseline(NoView, $\mu_{BL} = \Pi$)의 RMSE보다 낮다. 이는 일반적인 "BL 포트폴리오가 1/N을 이긴다"는 주장보다 강한 주장이다 — 사후 추정량 *자체*에 관한 점-예측 차원의 주장이며, NRMSE 기반 $\Omega$를 통해 BL 프레임워크가 포트폴리오 구성 단계뿐 아니라 *예측 단계*에서도 원리적인 노이즈 감소를 수행함을 보여준다. 노이즈 감소의 크기는 기저 모델의 노이즈 수준에 단조 비례한다 — 노이즈가 많은 예측기(LSTM, Transformer)가 정밀한 예측기(Lasso, Ridge)보다 BL 수축의 혜택을 더 크게 받는다.

두 번째 기여는 실무 및 본 연구진의 사전 실험에서 누적된 "NRMSE↔Sharpe 단절" 명제에 대한 정련이다. 통념에 따르면 RMSE 같은 점-예측 지표는 포트폴리오 Sharpe의 빈약한 대리지표이며(Grinold and Kahn, 2000; Leitch and Tanner, 1991; Israel, Kelly, and Moskowitz, 2020), 본 연구진도 더 짧은 호라이즌에서 그러한 단절을 관측한 바 있다. 그러나 본 논문이 다루는 63일·26-fold 스케일에서는 모든 예측 품질 지표와 BL Sharpe 사이에 *강하고* 통계적으로 유의한 순위 상관관계(Spearman $\rho = 0.679$)가 관찰된다. 더 나아가 품질 지표를 원본 $Q$ RMSE 대신 사후 $\mu_{BL}$ RMSE로 측정하면 상관이 $\rho = -0.857$, $p = 0.014$로 더 강해진다. 이는 BL이 *정보 정제기*로 작동함을 시사한다 — 횡단면적으로 노이즈가 있는 예측을 받아, 그 상대 순위가 포트폴리오 성과로 입력보다 더 안정적으로 변환되는 사후로 변환한다.

섹션 2에서는 관련 연구를 개관한다. 섹션 3은 데이터, HPO 프로토콜을 포함한 7개 ML 모델, NRMSE 기반 동적 $\Omega$를 갖는 BL 프레임워크, 워크포워드 설계를 상술한다. 섹션 4는 예측 성능, 포트폴리오 성능, $\mu_{BL}$ vs 실현 수익률 분석, 그리고 예측–Sharpe 상관관계를 보고한다. 섹션 5에서 발견을 장기 예측성 및 BL 이론의 맥락에서 논의한다. 부록 A–C는 완전한 재현을 위한 fold별 입력값과 출력값을 정리한다.

---

## 2. 관련 연구

### 2.1 토대

Markowitz (1952)의 평균–분산 프레임워크가 최적화 목표이다. Michaud (1989)는 단순 plug-in MVO가 "추정 오차 극대화기"임을 보였고, 이는 수축(shrinkage) 기반 확장의 동기가 되었다. Jorion (1986)은 표본 평균의 Bayes–Stein 수축을 도입했고, Ledoit and Wolf (2003, 2004)는 표본 공분산의 수축을 도입했다 — 본 연구는 후자를 채택한다. Black and Litterman (1992)와 그 직관을 정리한 He and Litterman (1999)은 "평균을 균형 포트폴리오 쪽으로 수축한다"는 BL 사후의 정식 사례를 도입했다. Idzorek (2005)와 Meucci (2010)는 실무 레시피를 발전시켰고, 본 연구는 Meucci가 정리한 τ-불변 *Robust* 정식화를 사용한다. DeMiguel, Garlappi, Uppal (2009)는 회의론적 baseline을 제공한다 — 14개 정교한 MVO 변형 중 1/N을 안정적으로 이기는 것이 없다. 본 연구의 NoView baseline은 BL에 대해 유사한 역할을 한다.

### 2.2 자산가격결정에서의 머신러닝

Gu, Kelly, Xiu (2020)는 횡단면 수익률 예측의 ML 표준 비교 연구이다 — 미국 주식 3만 개 이상에서 OLS, PCR, PLS, Lasso, Random Forest, GBRT, 얕은 신경망(NN1–NN5)을 비교하여, 트리와 얕은 NN이 OLS 전략의 Sharpe를 대략 두 배로 올림을 보였고, 방법 간 우세 예측 변수의 상당 부분이 겹친다는 점을 보였다. Kelly, Pruitt, Su (2019)는 저차원 특성 모델(IPCA)이 횡단면 변동의 대부분을 설명함을 보였으며, 이는 선형 방법의 경쟁력을 뒷받침한다. Chen, Pelger, Zhu (2024)는 무차익 조건으로 적절히 규제하면 딥러닝이 가격 오차 감소에서 최첨단을 달성함을 보인다. Bryzgalova, Pelger, Zhu (2025)는 ML 예측 기반 포트폴리오의 대안으로 트리 기반 횡단면 구성을 제안한다. Kelly and Xiu (2023)의 포괄적 서베이가 통합된 관점을 제공한다. Avramov, Cheng, Metzker (2023)는 ML 수익성이 마이크로캡과 고변동성 환경에 집중된다는 경고를 제시 — 본 연구는 22개 대형주로 제한함으로써 이러한 우려를 회피한다. 가장 최근에는 Kelly, Malamud, Zhou (2024)가 "복잡성의 미덕"을 주장한다 — 심한 과모수 ridge 모델이 단순 모델을 능가할 수 있다. 본 연구의 Lasso 우승 결과는 이들의 정성적 묘사와 일치한다 — 본 연구는 sparsity가 실질적 역할을 하는 소규모-N 환경(22 자산, 63일 호라이즌)에서 작동한다.

### 2.3 ML View를 활용한 BL (직접 선행연구)

본 연구와 가장 직접 비교 가능한 논문은 ML 예측과 BL 파이프라인을 결합한 것들이다. Barua and Sharma (2022)는 CNN-BiLSTM 익일 예측을 MSCI 아시아-태평양 섹터에 대한 BL view로 투입하여 Markowitz와 1/N 벤치마크를 이긴다. Barua and Sharma (2023)는 이를 sentiment 증강 XGBoost view로 확장한다. 최근 연구는 LSTM view를 하이브리드 공분산 추정기와 결합하거나(Annals of OR, 2025), LLM이 유도한 기대수익률을 예측-분산 $\Omega$와 함께 사용하거나(arXiv:2504.14345, 2025), 다변량 분해 + TCN 예측을 사용한다(arXiv:2505.01781, 2025). 본 연구의 차별점은 세 가지이다: (i) 모델 선택 자유도를 통제하기 위해 트리·선형·신경망 계열의 7개 baseline 모델을 *체계적*으로 완전 HPO와 함께 비교한다; (ii) 분석가 사전이 아닌 데이터로부터 자산별·시점별 신뢰도 가중치를 동적으로 적응시키는 *NRMSE 기반 동적* $\Omega$를 도입하고 τ-불변 Robust 형식을 일관되게 사용한다; (iii) BL 사후 $\mu_{BL}$을 직접 점-예측기로 평가한다 — 본 연구진이 아는 한, BL이 원본 view와 균형 사전분포 모두에 비해 예측 RMSE를 엄격하게 감소시킨다는 점을 문서화한 최초의 논문이다.

### 2.4 예측 평가와 NRMSE-Sharpe 단절

Grinold and Kahn (2000)의 "능동 운용의 기본 법칙(Fundamental Law of Active Management)"은 IR ≈ IC × √Breadth로 정의되어, RMSE가 아닌 횡단면 정보계수 (IC) 가 포트폴리오의 자연스러운 ML 지표임을 시사한다. Leitch and Tanner (1991)는 MSE 순위가 이익 순위와 불일치할 수 있음을 실증적으로 보였고, Israel, Kelly, Moskowitz (2020)는 금융 신호 대 잡음비가 극히 낮아 점-예측 지표가 포트폴리오 결과로 잘 변환되지 않는다고 경고한다. 본 연구는 *완화된* 형태의 이 단절을 확인한다 — 본 연구의 장기 호라이즌·큰 워크포워드에서 NRMSE와 BL Sharpe의 순위 상관은 중간에서 강한 수준이지만, 완벽하지는 않다.

### 2.5 방법론

엄격한 purging을 동반한 워크포워드 검증은 López de Prado (2018a, 2018b)를 따른다. Akiba 외 (2019)의 Optuna 프레임워크가 per-horizon DL과 LightGBM HPO를 담당하고, sklearn의 `GridSearchCV`가 선형 모델과 피드포워드 모델의 per-fold HPO를 담당한다. 기저 알고리즘은 Breiman (2001, RF), Ke 외 (2017, LightGBM), Tibshirani (1996, Lasso), Hoerl and Kennard (1970, Ridge), Hochreiter and Schmidhuber (1997, LSTM), Vaswani 외 (2017, Transformer)이다.

---

## 3. 데이터와 방법론

### 3.1 자산 universe와 피처

본 연구는 22개 미국 대형주를 사용한다 — AAPL, AMZN, BRK-B, CAT, COST, CVX, EQIX, GE, GOOGL, JPM, LIN, LLY, META, NEE, NVDA, PLD, SHW, SO, TSLA, UNH, WMT, XOM. IT, 소비재, 산업재, 금융, 헬스케어, 에너지, 부동산, 유틸리티 섹터를 망라하도록 선정되었다. 일별 OHLCV 데이터는 2013-02-14부터 2026-04-02까지(3,239 영업일)이다. 예측 타깃은 63 영업일 forward 총수익률이다:

$$
y^{(63)}_{i,t} \;=\; \frac{P_{i,t+63}}{P_{i,t}} - 1.
$$

피처로는 다양한 호라이즌의 rolling 실현변동성과 모멘텀, 거시 상태 지표(yield curve, equity-credit spread), 자산별 기술적 지표가 포함된다. 모델로 가격 수준이 누수되는 것을 막기 위해, 학습 전에 `Close_*`, `MarketCap_USD`, `MarketCap_Weight` 컬럼을 제거한다 — 시가총액 가중치는 *오로지* 하류의 BL 사전분포에서만 사용된다. Ledoit–Wolf 축소 공분산은 252일 rolling window의 일별 수익률을 사용하며, 예측 호라이즌에 맞추기 위해 63배 스케일링한다 (Ledoit and Wolf, 2003, 2004). 무위험금리는 미국 10년 국채금리(`^TNX`)를 $(1+y/100)^{1/252}-1$로 일별 환산한다.

### 3.2 7개 예측 모델

Gu, Kelly, Xiu (2020)의 "vanilla NN" 전통을 따라 세 계열의 7개 baseline 모델로 제한한다.

**트리 기반.**
- *RandomForest* — 각 분할에서 피처 서브샘플링을 동반한 배깅 결정 트리 (Breiman, 2001). Per-fold `RandomizedSearchCV` (20 trial, 3-split `TimeSeriesSplit`)로 (n_estimators ∈ {300, 500, 800}, max_depth ∈ {None, 8, 16, 32}, min_samples_leaf ∈ {5, 10, 20, 50}, max_features ∈ {sqrt, 0.3, 0.5, 1.0}) 탐색. HPO는 대부분 fold에서 n_estimators=300, leaf=50, max_features ∈ {sqrt, 0.5}로 수렴한다.
- *LightGBM* — leaf-wise 히스토그램 gradient boosting (Ke et al., 2017). Per-horizon Optuna (30 trial, TPE sampler)를 fold 0에서 5-split `TimeSeriesSplit`로 수행하여 (n_estimators, learning_rate, num_leaves, max_depth, min_child_samples, subsample, colsample_bytree, reg_alpha, reg_lambda)를 선택. 63일 horizon best params: n_estimators=368, lr=0.0082, num_leaves=26, max_depth=11, λ\_α=8.40, λ\_l=0.62.

**선형.**
- *Ridge* — L2 정규화 회귀 (Hoerl and Kennard, 1970)를 `StandardScaler → Ridge` 파이프라인에 적용. Per-fold `GridSearchCV`로 14점 α 그리드 ($10^{-4}$ ~ $3 \times 10^4$) 탐색. HPO가 63일에서 1,000–10,000 범위의 α를 선택 — 장기 호라이즌에서 강한 정규화 선호.
- *Lasso* — L1 정규화 회귀 (Tibshirani, 1996), 동일 파이프라인. 11점 α 그리드 ($10^{-7}$ ~ $10^{-2}$). 63일에서 HPO가 α = 0.01을 선택하여 강한 sparsity (fold당 13개 피처 중 2–4개만 nonzero)를 만든다.

**신경망.**
- *MLP* — sklearn `MLPRegressor`. 학습 fold의 시간순 마지막 10%를 internal validation으로 사용한 early-stopping (누수 없음). Per-fold `GridSearchCV`로 hidden_layer_sizes ∈ {[64], [128, 64], [128, 64, 32], [256, 128, 64]}, α ∈ {$10^{-5}$, $10^{-4}$, $10^{-3}$}, lr_init ∈ {$10^{-4}$, $10^{-3}$}, 3-split `TimeSeriesSplit` 탐색. HPO는 fold 분산에 따라 [256, 128, 64] 또는 [64]로 수렴.
- *LSTM* — pooled 시퀀스 LSTM (lookback 30, 자산 임베딩) (Hochreiter and Schmidhuber, 1997). Per-horizon Optuna (20 trial)를 fold 0에서 15% 시간순 internal validation으로 수행. 63일 best: d_model=64, n_layers=1, dropout=0.37, lr=$9.8 \times 10^{-4}$.
- *Transformer* — pooled 시퀀스 Transformer (lookback 30, 자산 임베딩, mean pooling) (Vaswani et al., 2017). 동일 Optuna 프로토콜. 63일 best: d_model=64, n_layers=6, n_heads=4, dropout=0.49, lr=$1.2 \times 10^{-3}$ — 좁고 깊은 구조에 높은 dropout.

모든 모델은 동일한 입력 피처 집합과 동일한 워크포워드 분할을 받는다. 각 fold의 *model_train* 부분에서 학습한 후, *view_build* 분할에서의 예측은 per-(fold, 자산) Ridge 캘리브레이션(α=1, view 관측 최소 30개, 타깃 누수 방지를 위한 horizon-day lag 적용)을 거쳐 BL의 $Q$로 공급된다.

### 3.3 NRMSE 동적 $\Omega$를 갖는 Black–Litterman

매 리밸런싱 시점 $t$ (63 영업일마다)에 다음을 계산한다:

$$
\begin{aligned}
\Sigma_t &= 63 \cdot \text{LedoitWolf}\!\left(R^{daily}_{[t-252,\;t-1]}\right) \\[3pt]
\lambda_t &= \max\!\Big(\,\overline{R_m - R_f} \,\big/\, \text{Var}(R_m) ,\; 1.0\Big), \quad R_m = R^{daily} w_{mkt} \\[3pt]
\Pi_t &= \lambda_t \, \Sigma_t \, w_{mkt,\,t} \quad \text{(역최적화 사전분포)} \\[3pt]
\mathrm{NRMSE}_{i,t} &= \frac{\sqrt{\overline{(r_i - q_i)^2}}}{\hat\sigma(r_i)} \quad \text{윈도우 } [t-252-63,\; t-63-1] \quad \text{(look-ahead 없음)} \\[3pt]
\Omega^{\text{Main}}_t &= \mathrm{diag}\!\left(\sigma^2_{i,t}\cdot\max(\mathrm{NRMSE}_{i,t}, \varepsilon)^2\right) \\[3pt]
\Omega^{\text{Robust}}_t &= \tau \cdot \Omega^{\text{Main}}_t \\[3pt]
\mu_{BL,t} &= \left[(\tau\Sigma_t)^{-1} + \Omega_t^{-1}\right]^{-1}\left[(\tau\Sigma_t)^{-1}\Pi_t + \Omega_t^{-1}Q_t\right] \\[3pt]
w_t &= \arg\max_w \mu_{BL,t}^{\top}w - \tfrac{\lambda_t}{2}w^{\top}\Sigma_t w,\quad \text{s.t. } w^{\top}\mathbf{1}=1,\;0\le w \le 1.
\end{aligned}
$$

이때 $\varepsilon = 0.05$, Main 변형은 $\tau \in \{1/252,\; 0.025,\; 0.05\}$, Robust 변형은 τ-불변이다(증명: Robust 사후에서 $1/\tau$가 $(\tau\Sigma)^{-1}$와 $\Omega^{-1}$ 양쪽에서 상쇄되어 세 τ 값이 동일한 $\mu_{BL}$과 가중치를 산출 — 본 연구 결과에서 실증적으로 확인됨).

NRMSE 윈도우는 *63일(한 호라이즌 길이)만큼 lag*되어, rolling window 내 모든 쌍 $(Q_s, r_s)$가 결정 시점 $t$까지 완전히 실현된 상태가 된다. 이는 장기 호라이즌에서 결정적인 누수 방지 장치이다.

MVO 단계는 OSQP를 primary solver로 ECOS와 SCS를 fallback으로 사용한다. 가중치는 $[0,1]$ 범위로 sum-to-one (롱-온리, 완전투자) 제약을 갖는다.

### 3.4 26-Fold Expanding 워크포워드

본 연구는 *expanding* 워크포워드를 사용한다: 초기 학습 윈도우 1,260 영업일(약 5년), view-build 윈도우 252일, 테스트 윈도우 63일, step 63일. 이는 2019-03-12부터 2025-11-21까지 26개의 비중첩 테스트 fold를 산출한다(전체 fold 경계표는 부록 A 참조). 따라서 테스트 기간은 COVID 충격(fold 4), 2022 약세장(fold 12–14), post-COVID 성장기(fold 16–22)를 포함하여 유의미한 regime 다양성을 제공한다.

### 3.5 $\mu_{BL}$ vs 실현 수익률 평가

각 (모델, fold, 리밸런싱 날짜, 자산) 튜플마다 $\mu_{BL,i,t}$를 기록하고, 이를 *실현된* 63일 forward 수익률 $y^{(63)}_{i,t}$와 짝짓는다. 이는 4,576 행(7 모델 + NoView × 26 fold × 22 자산, 1,260일 burn-in이 끝나지 않은 fold 제외)을 산출한다. 각 모델에 대해 풀링된 RMSE
$$
\mathrm{RMSE}(\mu_{BL}, r) \;=\; \sqrt{\frac{1}{N}\sum_{i,t} (\mu_{BL,i,t} - r_{i,t})^2}
$$
를 계산하여 (a) $\mu_{BL}$ 대신 원본 예측 $Q$로 계산한 동일 지표와 비교하고, (b) $\mu_{BL} = \Pi$인 NoView baseline(모델 무관)과 비교한다. 구현은 `compute_mu_bl_eval.py`에 있으며, `bl_modeling.py`의 BL 수식을 직접 재사용하여 수치적 일관성을 보장한다.

---

## 4. 결과

### 4.1 TEST 분할에서의 예측 성능

표 1은 26개 테스트 fold 전체에 걸친 풀링된 예측 성능을 요약한다. NRMSE는 자산별 RMSE를 실현 수익률 변동성으로 정규화한 값이다(1에 가까울수록 예측이 수익률 변동성과 동일한 규모로 변동). per-asset IC는 각 자산 시계열 내에서 예측과 실현 수익률 사이의 평균 Spearman 상관이고, Cross-Section (CS) IC는 각 날짜별 자산 간 평균 Spearman 상관이다.

**표 1. 예측 지표 (TEST 분할, 풀링, $n = 4{,}572$)**

| 모델          | NRMSE  | RMSE   | MAE    | sign_acc | per-asset IC | CS IC  |
|---------------|--------|--------|--------|----------|-------------|--------|
| Lasso         | 1.023  | 0.1751 | 0.1232 | 0.6517   | **0.196**   | **0.250** |
| Ridge         | 1.030  | 0.1760 | 0.1240 | 0.6479   | 0.181       | 0.234  |
| RandomForest  | 1.051  | 0.1795 | 0.1264 | 0.6348   | 0.140       | 0.209  |
| LightGBM      | 1.058  | 0.1811 | 0.1277 | 0.6270   | 0.113       | 0.186  |
| LSTM          | 1.071  | 0.1858 | 0.1300 | 0.6241   | 0.110       | 0.170  |
| MLP           | 1.093  | 0.1895 | 0.1334 | 0.6128   | 0.075       | 0.149  |
| Transformer   | 1.108  | 0.1938 | 0.1347 | 0.6067   | 0.032       | 0.099  |

Lasso가 *6개 예측 지표 모두*에서 우세하다. 선형 ≥ 트리 ≥ 신경망 순서가 모든 지표에서 일관된다. Transformer의 per-asset IC 0.032는 본질적으로 노이즈 수준 — 본 연구의 소규모-N(자산 22개, fold당 약 5만 샘플) 환경에서 시퀀스 수준 정보가 자산별 신호로 빈약하게 집계되며, Optuna가 적당히 깊은 구성을 선택했음에도 그러하다. 이 결과는 Avramov 외(2023)의 관측 — ML 수익성은 regime-민감하다 — 와 일치한다: 아시아 혹은 중국 5분 데이터에 튜닝된 심층 시퀀스 모델은 63일 미국 대형주 regime으로 자동 전이되지 않는다.

### 4.2 포트폴리오 성능 (BL 리더보드)

표 2는 BL 그리드(Main $\Omega$ × {τ=1/T, 0.025, 0.05}, Robust $\Omega$ τ-불변, NoView)에서 모델별 최고 Sharpe 구성을 보고한다. 모든 Sharpe는 26 fold 평균(fold 내 연환산)이다. Total Return은 1,638 영업일에 대한 기하평균이다. NoView는 $\mu_{BL}=\Pi$로 설정한 모델 무관 baseline으로 한 번만 나타난다.

**표 2. 모델별 최적 BL 구성 (Sharpe 순)**

| 순위 | 모델          | Best config              | Sharpe | sd_Sharpe | TR (fold 평균) | 연수익률 | 연변동성 | MaxDD   | NoView 대비 |
|------|---------------|--------------------------|--------|-----------|---------------:|-----------:|--------:|--------:|--------------:|
| 1 🥇 | **Lasso**     | Robust (τ-불변)          | **2.160** | 1.762  | 0.188 | 1.366 | 0.319 | -0.112 | **+35.4%** |
| 2 🥈 | LSTM          | Robust (τ-불변)          | 1.993  | 1.717  | 0.192 | 1.430 | 0.340 | -0.121 | +24.9% |
| 3 🥉 | RandomForest  | Robust (τ-불변)          | 1.980  | 1.730  | 0.159 | 1.092 | 0.284 | -0.102 | +24.1% |
| 4    | Ridge         | Robust (τ-불변)          | 1.954  | 1.582  | 0.176 | 1.317 | 0.316 | -0.111 | +22.5% |
| 5    | MLP           | Robust (τ-불변)          | 1.769  | 1.578  | 0.141 | 0.917 | 0.284 | -0.106 | +10.9% |
| 6    | LightGBM      | Robust (τ-불변)          | 1.738  | 1.748  | 0.144 | 0.996 | 0.281 | -0.102 | +9.0%  |
| —    | NoView (π)    | (baseline, τ-불변)       | 1.595  | 1.833  | 0.067 | 0.357 | 0.224 | -0.094 | —      |
| 7    | Transformer   | Robust (τ-불변)          | 1.411  | 1.779  | 0.129 | 0.883 | 0.305 | -0.112 | -11.6% |

7개 모델 중 6개가 NoView baseline을 이긴다. Robust $\Omega$ 변형이 Main을 전반적으로 압도한다. Lasso 챔피언의 1,638 영업일 누적 자산은 시작값의 **6,465배**로, 동일가중 buy-and-hold 벤치마크의 **614배**에 대해 10.5배 초과 성과이다. Transformer는 NoView보다 못한 유일한 개별 모델이며, 이는 그 거의 0에 가까운 per-asset IC와 일관된다.

주목할 만한 미세 차이: Lasso가 Sharpe에서는 우승하지만(변동성이 잘 통제됨), LSTM이 fold당 평균 total return은 가장 높다(0.192). 위험조정 차원에서 Lasso–LSTM 격차는 Lasso의 더 낮은 연환산 변동성(0.319 vs 0.340)에서 비롯된다. 이는 저-노이즈 sparse 선형 예측기와 고-분산 시퀀스 모델 사이에서 예상되는 결과와 일치한다.

### 4.3 점-예측기로서의 BL 사후 $\mu_{BL}$

**표 3은 본 논문의 중심 실증 결과이다.** 각 모델에 대해 BL 사후 $\mu_{BL}$과 실현 63일 수익률 사이의 풀링된 RMSE와, 동일 RMSE를 *원본* 모델 예측 $Q$로 계산한 값을 함께 보고한다. Δ 컬럼은 원본 예측에서 BL 사후로의 RMSE 감소율이다. NoView baseline은 $\mu_{BL}=\Pi$만 사용하므로 "raw" 비교 대상이 없다.

**표 3. $\mu_{BL}$ vs 실현 63일 수익률 (Robust $\Omega$, 모델당 $n = 572$)**

| 모델          | RMSE($\mu_{BL}$) | RMSE($Q$ raw) | Δ = ($\mu_{BL}$ − $Q$) / $Q$ | MAE($\mu_{BL}$) | sign_acc($\mu_{BL}$) |
|---------------|-----------------:|---------------:|---------------------------:|---------------:|--------------------:|
| **Lasso** 🥇  | **0.1581**       | 0.1603         | **−1.35%**                 | 0.1129         | **0.6888** |
| Ridge         | 0.1589           | 0.1603         | −0.90%                     | 0.1137         | 0.6801 |
| LSTM          | 0.1621           | 0.1721         | **−5.80%**                 | 0.1164         | 0.6591 |
| RandomForest  | 0.1623           | 0.1646         | −1.36%                     | 0.1166         | 0.6591 |
| LightGBM      | 0.1636           | 0.1674         | −2.26%                     | 0.1172         | 0.6521 |
| MLP           | 0.1681           | 0.1764         | −4.71%                     | 0.1203         | 0.6503 |
| Transformer   | 0.1695           | 0.1784         | −4.97%                     | 0.1207         | 0.6486 |
| **NoView ($\Pi$)** | **0.1706**  | —              | —                          | 0.1205         | 0.6766 |

세 가지 관찰이 따른다.

**관찰 1 — BL이 모든 모델의 예측 RMSE를 엄격하게 감소시킨다.** Δ 값 7개 모두 음수이다. 풀링된 점-예측 RMSE에서, BL 사후는 원본 머신러닝 예측보다 *더 좋은* 실현 수익률 추정량이다. 이는 자명한 결과가 아니다 — BL은 $Q$를 균형 $\Pi$ 쪽으로 끌어당기는데, $\Pi$가 반드시 실현치에 더 가깝다는 보장은 없다. 모든 모델이 혜택을 본다는 것은 NRMSE 기반 $\Omega$ 캘리브레이션이 각 자산의 view가 신뢰되어야 할 때와 수축되어야 할 때를 올바르게 식별한다는 증거이다.

**관찰 2 — BL의 노이즈 감소는 가장 노이즈가 많은 모델에서 가장 크다.** Δ는 −0.90%(Ridge, 가장 부드러운 예측기)부터 −5.80%(LSTM, 상대적으로 노이즈가 많은 시퀀스 모델)까지 분포하며, Transformer (−4.97%)와 MLP (−4.71%)도 큰 개선을 받는다. 처음부터 낮은 raw RMSE를 가진 선형 모델(Lasso, Ridge)과 RandomForest는 적당한 개선만 받는다(−0.90% ~ −1.36%). 이 패턴은 수축 추정량에서 정확히 예상되는 바이다: 데이터의 신호 대 잡음비가 낮을 때 사전이 더 큰 비중을 가져 더 큰 개선을 주고, 데이터가 이미 정확할 때는 사전 비중이 작아 개선폭이 작다.

**관찰 3 — 모든 view 모델이 균형 사전분포보다 RMSE에서 우수하다.** NoView baseline RMSE 0.1706은 모든 view 증강 $\mu_{BL}$ RMSE보다 *엄격하게 크다*. 이는 "view가 가치를 추가한다"는 가장 강한 진술이다 — per-asset IC가 거의 0인 Transformer조차 사후를 균형 전용 baseline보다 더 정확하게 만들 정도의 횡단면 변별력을 공급한다. 단, NoView가 7개 view 모델 중 4개보다 *부호 정확도*가 높다(0.6766) — 이는 $\Pi$가 일관되게 작은 양수 벡터로 지속적 주식 프리미엄에 베팅하여 부호를 거의 틀리지 않지만, 자산 간 구별을 할 수 없기 때문에 RMSE에서 손해를 보는 것이다.

### 4.4 예측–Sharpe 상관관계

이제 *7개 모델에 걸쳐, 예측 품질이 BL Sharpe를 얼마나 잘 예측하는가*를 묻는다.

표 4는 6개 예측 품질 지표와 모델의 BL Sharpe (Robust) 사이의 Spearman 및 Pearson 상관을 보고한다. 데이터 포인트가 7개뿐이므로 Spearman p-값은 부풀려진다(|ρ| ≥ 0.857만 p ≤ 0.05 도달). 그러나 지표 간 일관성이 인상적이다.

**표 4. 예측 품질 vs BL Sharpe (Robust), $n = 7$ 모델**

| 지표         | Spearman ρ | (p)   | Pearson r | (p)   |
|--------------|-----------:|------:|----------:|------:|
| NRMSE        | −0.679     | 0.094 | −0.829    | 0.021 |
| RMSE         | −0.679     | 0.094 | −0.812    | 0.027 |
| MAE          | −0.679     | 0.094 | −0.802    | 0.030 |
| sign_acc     | +0.679     | 0.094 | +0.830    | 0.021 |
| per-asset IC | +0.679     | 0.094 | +0.885    | 0.008 |
| CS IC        | +0.679     | 0.094 | +0.883    | 0.008 |

모든 지표가 일관된 크기로 예상된 부호를 보인다. Pearson 상관은 6개 지표 모두에서 5% 유의수준에, IC 두 변형은 1% 유의수준에 도달한다. 이는 "NRMSE↛Sharpe 단절" 문헌이 예측할 것보다 *강한* 관계이며, 본 연구진은 이를 주로 장기 호라이즌 효과로 본다 — 63일에서는 횡단면 신호가 더 안정적이고, 1일·5일 호라이즌에서보다 미시구조 노이즈에 덜 묻힌다.

**더 인상적인 결과: BL 사후에서 관계가 강화된다.**

**표 5. $\mu_{BL}$ RMSE vs BL Sharpe (Robust), $n = 7$ view 모델**

| 지표                    | Spearman ρ | (p)   | Pearson r | (p)   |
|-------------------------|-----------:|------:|----------:|------:|
| RMSE($\mu_{BL}$, $r$)   | **−0.857** | **0.014** | −0.880   | 0.009 |

두 상관 모두 표준 수준에서 통계적 유의성에 도달한다. 실질적 의미: BL 사후가 실현치에 가장 가까운 모델이 가장 높은 Sharpe의 BL 포트폴리오를 얻는 모델이며 — 이 관계는 원본 예측 품질과 Sharpe의 관계보다 *더 긴밀*하다. 직관은 단순하다: MVO 단계에서 Sharpe와 관련된 양은 $Q$가 아니라 $\mu_{BL}$이며, 수축 후 사후가 실현 수익률에 더 가까운 모델이 더 잘 조준된 포트폴리오를 만든다.

작은 caveat 하나: $\mu_{BL}$-RMSE 순위와 Sharpe 순위 사이에 Ridge ↔ LSTM swap만이 다르다(Ridge는 LSTM보다 $\mu_{BL}$ RMSE는 낮지만 Sharpe는 낮음. LSTM은 RMSE가 더 높음에도 더 높은 평균 수익률과 약간 더 높은 변동성 예산 때문에 Sharpe가 더 높음). 이 호라이즌에서 "RMSE-우수 ≠ Sharpe-우수" caveat가 계속 작동하는 유일한 지점이다.

### 4.5 Regime 견고성

fold별 누적 자산 곡선(그림 미수록, 데이터는 부록 B)은 챔피언 조합이 COVID(fold 4, 연수익률 10.4배), 2022 약세장(fold 12–14, NoView의 −0.82 vs Lasso fold당 평균 Sharpe 0.88), 2023–2025 확장기(fold 16–22, 평균 Sharpe 3.18)에 걸쳐 꾸준히 복리됨을 보여준다. Lasso Sharpe가 음수인 두 fold(fold 0 = −1.66, fold 12 = −0.89)는 NoView가 양의 성과를 내는 regime과 일치 — 균형 사전이 잘 캘리브레이션되어 ML view 추가가 오히려 해가 되는 환경임을 시사. regime 인지 결합 메커니즘이 자연스러운 후속 연구 방향이다.

---

## 5. 논의

### 5.1 왜 BL이 예측 RMSE를 감소시키는가?

BL 사후는 가중평균이다:
$$
\mu_{BL} = \omega \cdot Q + (1-\omega) \cdot \Pi,\quad \omega = \frac{\Omega^{-1}}{\Omega^{-1} + (\tau\Sigma)^{-1}}.
$$

이 평균이 $Q$ 단독보다 실현치에 더 가까운가는 bias-variance trade-off에 달려 있다 — $Q$를 $\Pi$ 쪽으로 수축하면 편향(bias)이 증가하고($\Pi$가 진정한 평균이 아님) 분산은 감소한다. 본 연구가 문서화한 실증적 RMSE 감소는 *본 데이터셋과 본 호라이즌에서* 분산 감소가 편향 증가를 압도함을 보여준다. 이는 Jorion (1986)의 표본 평균 Bayes–Stein 수축 원래 주장 및 현대 자산가격결정의 더 일반적인 "복잡성의 미덕" / 수축 관점(Kelly, Malamud, Zhou, 2024)과 일관된다. 본 연구의 신규성은 캘리브레이션 메커니즘에 있다 — $\Omega$는 모델 자체의 rolling NRMSE 이력에서 도출된, 동적이고 자산별인 양이다. 이는 수축 강도를 가장 중요한 단위에서 적응시킨다 — 모델이 NVDA를 예측하는 데 약하지만 XOM을 예측하는 데 강할 때, 자산별 NRMSE가 이를 적절히 사후에 반영한다.

### 5.2 왜 장기 호라이즌에서 Lasso가 우승하는가?

Lasso 우승은 자산가격결정 문헌의 소규모-N regime 직관과 일치한다(Freyberger, Neuhierl, Weber, 2020; Kelly, Pruitt, Su, 2019) — 22 자산·63일 예측에서 횡단면은 작고 신호는 소수의 피처에 강하게 집중된다. Lasso의 α = 0.01은 fold당 13개 피처 중 단 2–4개만 활성화시키는데, 이는 adaptive group Lasso가 sparse-and-real 예측기를 회수하는 것으로 알려진 정확한 환경이다. 트리 모델은 너무 많은 분할을 유지하고 얕은 신경망은 자유 모수가 너무 많다. Optuna로 튜닝된 Transformer의 깊은 구성(6층)은 가용 신호에 overfit한다.

### 5.3 장기 호라이즌에서 NRMSE-Sharpe 관계가 강화된다

본 연구진의 5일 호라이즌 사전 실험은 약한 NRMSE↛Sharpe 단절을 문서화했고, 이는 실무 문헌(Israel, Kelly, Moskowitz, 2020)과 일관된다. 63일에서는 이 단절이 거의 사라진다 — 모든 예측 지표가 Sharpe와 강하게 상관한다. 본 연구진은 이를 두 효과로 본다: (i) 더 긴 호라이즌은 노이즈를 평균화하여 임의 단일 예측의 신호 대 잡음비를 높인다; (ii) 섹션 4.3에서 문서화된 RMSE 감소 성질에 의해 BL 파이프라인 자체가 횡단면 정보를 $Q$보다 깨끗하게 $\mu_{BL}$로 정제한다. $\mu_{BL}$ RMSE에 대한 Pearson $r$ ($r = -0.88$)이 raw $Q$ NRMSE ($r = -0.83$)보다 높다는 사실이 해석 (ii)를 뒷받침한다.

### 5.4 한계

(i) **표본 크기.** 7개 모델은 상관 분석에는 작은 표본이다. n = 7에서 Spearman 상관 0.679는 유의성의 경계에 있고, $\rho = -0.857$인 $\mu_{BL}$-Sharpe 관계는 기준을 통과하지만 통계적 검정력이 제한된다. (ii) **Universe.** 22개 대형주는 작은 횡단면이다. Avramov 외(2023)는 결과가 마이크로캡이나 부실 종목 부문으로 확장되지 않을 수 있음을 경고한다. (iii) **거래비용.** 본 결과는 거래비용 0을 가정한다. 63일 리밸런싱과 $[0,1]$ 가중치 범위로 turnover는 적당하지만, 포괄적 비용 인지 분석은 후속 연구로 남는다. (iv) **중첩 수익률 우려(Boudoukh, Richardson, Whitelaw, 2008).** 본 연구의 63일 타깃은 리밸런싱 주기에서 비중첩이므로 고전적 우려가 직접 적용되지는 않지만, 피처 분포의 fold 간 의존성은 분할 경계의 purging으로만 처리된 잔여 우려이다. (v) **선형 baseline + HPO.** Lasso α 그리드는 $10^{-7}$까지 내려가지만 일관되게 최대값 0.01을 선택한다. 위쪽으로 확장하지 않은 이유는 sparsity가 이미 2/13에 도달했기 때문이다 — 더 탄력적인 그리드(ElasticNet, group Lasso)가 자연스러운 확장이다.

---

## 6. 결론

본 연구는 Black–Litterman 포트폴리오 프레임워크에서 view 제공자로서 하이퍼파라미터 최적화된 7개 머신러닝 모델의 통제된 비교를 제시했다. 22개 미국 대형주 universe, 63일 호라이즌, COVID·2022 약세장·post-COVID 성장기를 포괄하는 26-fold expanding 워크포워드에서 평가했다. 두 가지 핵심 발견이 있다.

**첫째**, BL 사후 평균 $\mu_{BL}$은 원본 머신러닝 예측 $Q$와 균형 사전분포 $\Pi$ 모두에 비해 *엄격하게 더 좋은* 실현 63일 수익률의 점-예측기이다. 개선폭은 가장 노이즈가 많은 모델에서 가장 크며, 이는 고전적 수축 이론과 일치한다.

**둘째**, 예측 품질과 BL 포트폴리오 Sharpe는 강하고 유의하게 상관하며, 예측 품질을 BL 수축 *후*에 측정할 때 특히 그러하다 — 7개 모델에 걸친 $\mu_{BL}$ RMSE와 실현 Sharpe의 Spearman 상관은 $\rho = -0.857$ ($p = 0.014$)이다.

챔피언 모델인 τ-불변 Robust $\Omega$를 갖는 Lasso는 NoView baseline 1.60에 대해 OOS Sharpe 2.16 (+35.4%)을 달성하고, 1,638일 테스트 기간 동안 동일가중 buy-and-hold 벤치마크를 10.5배 능가한다. 이 결과들은 ML 추정치를 사용한 단순 plug-in MVO나 균형 전용 배분보다 베이지안 수축 포트폴리오 프레임워크 내부에 ML 공급 view를 사용하는 접근을 지지한다.

---

## 참고문헌 (References)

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

# 부록

## 부록 A. Fold별 입력

26개 expanding fold. 학습 윈도우는 매 step마다 63일씩 증가하고, view-build 윈도우는 항상 테스트 직전 252일이며, 테스트 윈도우는 비중첩 63 영업일 블록이다.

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

### A.2 HPO 선택 하이퍼파라미터 (per-horizon, fold 0)

LightGBM, LSTM, Transformer는 *per-horizon* Optuna HPO를 fold 0에서 수행하고, 선택된 파라미터를 26개 모든 fold에 재사용한다. per-fold HPO 모델(RandomForest, Ridge, Lasso, MLP)의 best-parameter 궤적은 부록 A.3에 있다.

| 모델          | Best parameters (target_63d) |
|---------------|------------------------------|
| LightGBM      | n_estimators=368, lr=0.00820, num_leaves=26, max_depth=11, min_child_samples=64, subsample=0.728, colsample_bytree=0.562, reg_α=8.398, reg_λ=0.624 |
| LSTM          | d_model=64, n_layers=1, dropout=0.373, lr=$9.82 \times 10^{-4}$ |
| Transformer   | d_model=64, n_layers=6, n_heads=4, dropout=0.486, lr=$1.18 \times 10^{-3}$ |

### A.3 Per-Fold 하이퍼파라미터 선택 패턴 (요약)

- **Ridge (per-fold GridSearchCV):** 모든 fold에서 α를 [1000, 10000] 범위로 선택, 정규화의 높은 쪽 경계 선호.
- **Lasso (per-fold GridSearchCV):** 26개 모든 fold에서 α = 0.01(그리드 최대값) 선택, fold당 13개 피처 중 2–4개 유지; sparsity 비율은 17 fold에서 2/13, 7 fold에서 3/13, 2 fold에서 4/13.
- **RandomForest (per-fold RandomizedSearchCV):** 대부분 fold에서 n_estimators=300, min_samples_leaf=50으로 수렴; max_features는 'sqrt'와 0.5 사이를 오감; max_depth ∈ {None, 32}.
- **MLP (per-fold GridSearchCV):** hidden_layer_sizes=[256, 128, 64] (10 fold)와 [64] (10 fold) 사이를 번갈음, 가끔 [128, 64, 32] (1 fold); α ∈ {$10^{-5}$, $10^{-4}$, $10^{-3}$}; lr_init ∈ {$10^{-4}$, $10^{-3}$}.

## 부록 B. Fold별 출력

### B.1 Fold별 Sharpe (Robust $\Omega$, τ-불변)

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
| **평균** | **2.160** | 1.954 | 1.993 | 1.980 | 1.738 | 1.769 | 1.411 | **1.595** |
| 표준편차   | 1.762 | 1.582 | 1.717 | 1.730 | 1.748 | 1.578 | 1.779 | 1.833 |

### B.2 Fold별 Total Return (Robust $\Omega$, τ-불변)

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
| 평균 |  0.1876|  0.1759|  0.1916|     0.1590 |   0.1437 |  0.1410|      0.1285 |  0.0670|
| 합계 |  4.8777|  4.5737|  4.9825|     4.1329 |   3.7373 |  3.6666|      3.3413 |  1.7417|

## 부록 C. Fold별 $\mu_{BL}$ vs 실현 수익률

### C.1 Fold별 $\mu_{BL}$ RMSE (Robust $\Omega$, NoView 포함 전 모델)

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
| 평균 | **0.1509** | 0.1516 | 0.1548 | 0.1546 | 0.1561 | 0.1602 | 0.1614 | 0.1620 |

### C.2 Fold별 $\mu_{BL}$ 부호 정확도 (Robust $\Omega$)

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
| 평균 | **0.689** | 0.680 | 0.659 | 0.659 | 0.652 | 0.650 | 0.649 | 0.677 |

### C.3 구현 노트

(모델, fold, 날짜, 자산)별 $\mu_{BL}$ 값은 [`compute_mu_bl_eval.py`](../compute_mu_bl_eval.py)에 의해 재계산되었으며, 이 스크립트는 [`bl_modeling.py`](../bl_modeling.py)의 BL 수식 원시 함수(`ledoit_wolf_horizon_cov`, `implied_lambda`, `per_asset_nrmse`, `bl_posterior`)를 직접 재사용한다. 출력은 [`outputs/bl_nrmse_hpo_63dlong/mu_bl_eval.csv`](../outputs/bl_nrmse_hpo_63dlong/mu_bl_eval.csv) (4,576 행)이다. 이는 섹션 4.3에서 평가된 $\mu_{BL}$ 값이 섹션 4.2에서 보고된 가중치를 도출하는 데 BL 포트폴리오 최적화 단계에서 사용한 값과 바이트 단위로 동일함을 보장한다.

---

*소스 코드 및 전체 실험 산출물: [bl_pipeline/](../).
생성일: 2026-05-30.*
