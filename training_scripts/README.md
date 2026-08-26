# training_scripts/

Original walk-forward trainers that produced the per-model parquets
bundled under `../data/predictions/`. They are kept here for full
reproducibility but are **NOT auto-invoked** by `predict.py` — the main
pipeline operates on the cached parquets.

Each script reads `bl_v3_dataset.csv` (and `ohlc_all.parquet` for the
Kronos family), trains its model on the 5-fold expanding walk-forward,
and writes a `per_prediction*.parquet` whose schema matches what
`predict.py` expects.

## File index

| Script                          | Models produced                                                                                   |
|---------------------------------|---------------------------------------------------------------------------------------------------|
| `run_5fold_pipeline.py`         | initial 5-fold pipeline (not used directly here)                                                  |
| `run_expanding_pipeline.py`     | GBM (LightGBM, CatBoost, LGB+CB ensemble) on expanding 5-fold                                     |
| `run_transformer_pipeline.py`   | Transformer_S (pooled, lookback=30, d=64)                                                         |
| `run_patchtst_tft.py`           | PatchTST_S, TFT_S                                                                                  |
| `run_large_dl.py`               | Transformer_L, PatchTST_L, TFT_L (d=128, 4 layers)                                                |
| `run_xl_dl.py`                  | Transformer_XL, PatchTST_XL, TFT_XL (d=256, 6 layers — capacity-ceiling test)                     |
| `run_diverse_dl.py`             | LSTM_L, CNN1D_L, MLP_L (heterogeneous backbones) + 6-way Ridge ensembles                          |
| `run_dl_ensemble.py`            | Ens_3way_DL (champion: 1/3 average of Transformer_L + PatchTST_L + TFT_L), Ens_4way_DL_GBM        |
| `run_dl_weighting.py`           | 5 weighting variants of 3-way DL: equal, inv_nrmse, inv_mae, signacc_softmax, grid_optimal       |
| `run_dl_ridge_meta.py`          | 3-way DL Ridge meta-learner variants (global_a1, per_asset_a1, per_asset_a10)                     |
| `run_kronos_expanding.py`       | Kronos zero-shot (raw + Ridge-calibrated) using HPO-tuned inference params                        |
| `fine_tune_kronos.py`           | 8-epoch pooled fine-tuning of Kronos-small on 22-asset US daily (cutoff 2023-04-24)               |
| `run_kronos_finetuned.py`       | Kronos fine-tuned (raw + Ridge-calibrated) using the fine-tuned checkpoint                         |

## Dependencies

These scripts rely on additional source modules from the parent capstone
project that are **not** copied into this package:

- `src/data/csv_adapter.py`, `src/data/splitters.py` — data IO
- `src/forecasting/ml/lightgbm.py` — LightGBMForecaster wrapper
- `src/experiments/run_static_bl_views.py` — earlier BL helpers
- `kronos/Kronos_repo/model/` — Kronos foundation model code
- HPO output jsons under `outputs/lgbm_methodology/` and `outputs/main_predict_tuned/`

If you want to retrain end-to-end, place this `bl_pipeline/` next to
the original capstone repo and adjust the `sys.path.insert(...)` lines
at the top of each script.
