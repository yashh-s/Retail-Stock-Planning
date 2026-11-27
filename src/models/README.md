# src/models: model benchmarking

Scripts for the model benchmark. They use Team A's modules in `src/` (via `config.py`) and
do not change them. Run them from anywhere with `python src/models/<file>.py`.
All outputs go to `report/bench/`. Setup: `requirements.txt` (Python 3.11 or 3.12). XGBoost uses a GPU if present, otherwise the CPU.

| File | What it does |
|---|---|
| `config.py` | Paths, `random_state=42`, dataset table, `load`, `feature_columns`, `rows`. Test rows are blocked unless `allow_test=True` (only the future `final_test.py`). |
| `pca_block.py` | `PCAFeatures` transformer: impute (train median), log1p, standardise, PCA on the sales-level block; other columns pass through. `python src/models/pca_block.py` runs a synthetic self-test. |
| `check_env.py` | Library versions, GPU, tiny XGBoost test on cuda and cpu. Writes `env.json`. |
| `pca_scree.py` | Scree plot, loadings, block correlation and K at 80/90/95% on TRAIN rows, log1p vs raw. Use it to choose the number of components. |
| `registry.py` | One entry per model (encoding, param grid, builder, optional `depends_on`). Add a model here; `train.py` needs no change. |
| `train.py` | Tunes the registered models on the val split and keeps the best of each (rf, pca_rf). Writes the tuning log, results, predictions, saved model and importances. |

## Run order

1. `python src/models/check_env.py`
2. `python src/models/pca_scree.py --dataset favorita_v1`

3. `python src/models/train.py --dataset favorita_v1 --models rf pca_rf`
   (pca_rf reuses the best rf params, from the same run or from the tuning log; `--quick` uses 150 series
   for a test run, adds a `_quick` suffix to every output name and its numbers are not reportable).

Outputs of `train.py`: `report/bench/<prefix>_tuning_log.csv`, `<prefix>_results.csv`,
`<prefix>_<model>_importance.csv`, `preds/<prefix>_<model>_val.parquet`, `models/<prefix>_<model>.joblib`.
Test rows are never read; only the future `final_test.py` may use them.
