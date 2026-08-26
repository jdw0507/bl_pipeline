# bl_pipeline — Black-Litterman with NRMSE-based dynamic Omega

Self-contained reproduction package for the BL-NRMSE experiment.

## Layout

```
bl_pipeline/
├── config.yaml               # Single source of truth (paths, model list, BL params)
├── predict.py                # MAIN 1: consolidates per-model parquets -> all_predictions.parquet
├── bl_modeling.py            # MAIN 2: runs the BL grid + leaderboard
├── README.md                 # this file
├── data/
│   ├── bl_v3_dataset.csv     # main wide-format panel (Date, Close_*, Return_5d_*, MarketCap_Weight_*, ...)
│   ├── ohlc_all.parquet      # 22-asset daily OHLC (used only by Kronos trainers; not needed for the BL grid)
│   └── predictions/          # 33 per-model parquets (the artifacts of all the model trainings)
│       ├── LightGBM.parquet
│       ├── CatBoost.parquet
│       ├── ...
│       └── Kronos_finetuned_cal.parquet
├── lib/
│   ├── data_io.py            # self-contained data loading + walk-forward splits
│   └── training/             # all 33 model trainers (dispatched by predict.py)
│       ├── calibration.py    #   shared Ridge per-(fold, asset) recalibration
│       ├── gbm.py            #   LightGBM / CatBoost trainers
│       ├── dl_arch.py        #   PyTorch arch: Transformer, PatchTST, TFT, LSTM, CNN1D, MLP
│       ├── dl_pooled.py      #   unified pooled walk-forward DL trainer
│       ├── ensembles.py      #   weighted average + Ridge meta-learner
│       └── kronos.py         #   Kronos zero-shot inference + fine-tuning
├── training_scripts/         # original walk-forward trainers for each model family (reference; NOT auto-invoked by predict.py)
│   ├── run_5fold_pipeline.py
│   ├── run_transformer_pipeline.py
│   ├── ...
│   └── fine_tune_kronos.py
└── outputs/                  # filled by predict.py / bl_modeling.py
    ├── all_predictions.parquet
    └── bl_nrmse/
        ├── yields_TNX.parquet
        ├── bl_nrmse_summary.csv
        └── bl_nrmse_leaderboard.csv
```

## Usage

Only **two** scripts to operate. Both read `config.yaml`.

### 1. Train ML models + consolidate predictions

```powershell
python predict.py
```

For each model listed in `config.predict.train_from_scratch`, fits the
model on each fold's training window (walk-forward, 5 folds expanding)
and produces y_pred for the view_build + test windows. Then applies
per-(fold, asset) Ridge calibration on view_build to correct
train/test covariate shift. Finally consolidates ALL enabled models
(freshly trained + bundled) into `outputs/all_predictions.parquet`.

**All 33 models trainable from scratch via `predict.py`** (toggle via
`config.predict.train_from_scratch`):

| Family       | Members                                                                              | Compute       |
|--------------|--------------------------------------------------------------------------------------|---------------|
| GBM          | LightGBM, CatBoost, LGB_CB_Ensemble                                                  | CPU, ~minutes |
| DL Small     | Transformer_S, PatchTST_S, TFT_S                                                     | GPU, ~5min ea |
| DL Large     | Transformer_L, PatchTST_L, TFT_L                                                     | GPU, ~20min ea|
| DL XL        | Transformer_XL, PatchTST_XL, TFT_XL                                                  | GPU, ~40min ea|
| Diverse      | LSTM_L, CNN1D_L, MLP_L                                                               | GPU, ~10min ea|
| Ensembles    | Ens_3way_DL, Ens_4way_DL_GBM, Ens_3way_*, Ens_6way_*                                  | trivial       |
| Kronos       | Kronos_zeroshot_{raw,cal}, Kronos_finetuned_{raw,cal}                                | GPU, hours    |

Architectures and trainers live under `lib/training/`. The default
`train_from_scratch` list only includes the GBM family for fast iteration;
uncomment lines in `config.yaml` to retrain additional models. Anything
not in `train_from_scratch` is loaded from the bundled parquets under
`data/predictions/`.

For full re-training of all 33 models, expect **5-8 hours on GPU**.

Kronos requires the external [Kronos repo](https://github.com/NeoQuasar/Kronos)
on the Python path; set `config.predict.kronos.repo_path` to the local clone.

Options:
- `--no-csv` skip writing the (~200 MB) CSV mirror; keep parquet only.
- `--only-consolidate` skip the ML training; just consolidate bundled parquets.
- `--config path/to/config.yaml` use an alternative config file.

Tweak `config.predict.lightgbm_params` / `catboost_params` to override
the (modest) default hyperparameters, or `train_from_scratch` to add /
remove models.

### 2. Run BL backtest

```powershell
python bl_modeling.py
```

Reads `outputs/all_predictions.parquet` + `data/bl_v3_dataset.csv`,
downloads ^TNX (cached afterwards), runs the BL grid, and writes:
- `outputs/bl_nrmse/bl_nrmse_summary.csv` — one row per (model, config, fold)
- `outputs/bl_nrmse/bl_nrmse_leaderboard.csv` — aggregated over folds, sorted by Sharpe
- `outputs/bl_nrmse/yields_TNX.parquet` — cached risk-free rate

Total runtime: ~2 min for the full 33-model x 6-config grid.

## Dependencies

Python 3.11 with:

```
numpy
pandas
pyarrow
pyyaml
scikit-learn
cvxpy
yfinance
```

GPU is NOT required for the BL grid. Predict.py also doesn't need GPU
(it only consolidates pre-computed parquets).

`training_scripts/` (reference) additionally need torch, torchvision,
lightgbm, catboost, transformers, einops, and the external
[Kronos repo](https://github.com/NeoQuasar/Kronos) for Kronos training.

## Configuration

All experimental parameters live in `config.yaml`. Key sections:

- `paths` — relative paths to data and outputs
- `assets` — 22-asset universe
- `walk_forward` — initial_train / view_build / test / step (5-fold expanding)
- `models` — full model list with `include` toggle per model
- `bl` — BL hyperparameters:
  - `T_win: 252` rolling window
  - `epsilon_nrmse: 0.05` NRMSE floor
  - `lambda_floor: 1.0` minimum implied risk aversion
  - `taus` — sweep values (1/252, 0.025, 0.05)
  - `omega_types` — Main, Robust
  - `mvo` — long-only, sum=1, w in [0, 1] (unbounded individual cap)

## Method recap

Each rebalance date *t* (every 5 trading days):

1. Σ_t = 5 × LedoitWolf(daily_returns[t-252 : t])   # 5d-scaled covariance
2. R_m,τ = w_mkt_t ⋅ r_τ        # market portfolio return
3. λ_t = mean(R_m − R_f) / var(R_m), floored at λ_floor
4. Π_t = λ_t Σ_t w_mkt_t        # prior
5. P = I₂₂ (absolute view on each asset)
6. Q_t = ML predicted 5d return at t (from all_predictions.parquet)
7. NRMSE_i,t = √(mean((r−q)²)) / std(r), over [t-252, t-1]
8. Ω_t,Main_i  = σ²_i · max(NRMSE_i, ε)²
   Ω_t,Robust_i = τ · σ²_i · max(NRMSE_i, ε)²
9. μ_BL = [(τΣ)⁻¹ + Ω⁻¹]⁻¹ · [(τΣ)⁻¹Π + Ω⁻¹Q]
10. w_t = argmax μ_BL'w − (λ/2) w'Σw,  s.t. Σw=1, 0 ≤ w ≤ 1

Then hold w_t for the next 5 days, compound daily portfolio returns,
roll to next rebalance.

**Mathematical fact:** With Ω_Robust = τ·A, the 1/τ factor cancels in
the BL posterior, so Robust is τ-invariant. The 3 τ values for Robust
give identical results; this is reported in the leaderboard as
redundant rows for diagnostic transparency.

## Headline result

Top 5 by mean Sharpe (5 folds, 2024-04-24 → 2026-01-26):

| Model                       | Best config | Sharpe |
|-----------------------------|-------------|--------|
| Ens_3way_signacc_softmax    | Robust      | 2.668  |
| Ens_3way_DL (champion)      | Robust      | 2.655  |
| Ens_3way_inv_mae            | Robust      | 2.655  |
| Ens_3way_inv_nrmse          | Robust      | 2.655  |
| Ens_3way_equal              | Robust      | 2.655  |

NoView baseline (unbounded MVO): Sharpe **2.020**
Top model vs NoView lift: **+32.1%**

## Regenerating per-model predictions

The 33 parquets under `data/predictions/` are bundled — re-running them
takes hours on GPU. To regenerate any one, see the corresponding script
in `training_scripts/`. These scripts depend on additional helpers
(LightGBM HPO outputs, the Kronos repo for foundation-model inference)
that are not bundled here; refer to the parent capstone project.

## Notes

- Rebalance frequency = prediction horizon = 5 trading days (matches
  the ML target).
- No transaction costs are deducted (consistent with the upstream
  experiments).
- The NRMSE window aligns with each fold's view_build by construction,
  so the per-asset NRMSE uses only that fold's own model predictions
  (fold-aware Q pivoting in `bl_modeling.py`).
- ^TNX is the **10-year** US Treasury yield (per request). The yield
  is converted to per-trading-day rate via `(1 + y/100)^(1/252) − 1`.
