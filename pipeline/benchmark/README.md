# pipeline/benchmark: model benchmarking

Scripts for the model benchmark. They import Team A's modules from `pipeline/data_prep/`
(`from pipeline.data_prep import features, metrics`) and do not change them. Run them **from the repo root**
as modules: `python -m pipeline.benchmark.<file>`.
All outputs go to `pipeline/datasets/favorita/` (`results/`, `preds/`, `models/`; paths come from `pipeline/paths.py`). Setup: `requirements.txt` (Python 3.11 or 3.12). XGBoost uses a GPU if present, otherwise the CPU.

| File | What it does |
|---|---|
| `config.py` | Paths, `random_state=42`, dataset table, `load`, `feature_columns`, `rows`. Test rows are blocked unless `allow_test=True` (only the future `final_test.py`). |
| `pca_block.py` | `PCAFeatures` transformer: impute (train median), log1p, standardise, PCA on the sales-level block; other columns pass through. `python -m pipeline.benchmark.pca_block` runs a synthetic self-test. |
| `check_env.py` | Library versions, GPU, tiny XGBoost test on cuda and cpu. Writes `env.json`. |
| `pca_scree.py` | Scree plot, loadings, block correlation and K at 80/90/95% on TRAIN rows, log1p vs raw. Use it to choose the number of components. |
| `registry.py` | One entry per model (encoding, param grid, builder, optional `depends_on`). Add a model here; `train.py` needs no change. |
| `train.py` | Tunes the registered models on the val split and keeps the best of each (rf, pca_rf). Writes the tuning log, results, predictions, saved model and importances. |

## Run order

1. `python -m pipeline.benchmark.check_env`
2. `python -m pipeline.benchmark.pca_scree --dataset favorita_v1`

3. `python -m pipeline.benchmark.train --dataset favorita_v1 --models rf pca_rf`
   (pca_rf reuses the best rf params, from the same run or from the tuning log; `--quick` uses 150 series
   for a test run, adds a `_quick` suffix to every output name and its numbers are not reportable).

**`--reuse-log`** (optional): a grid cell that already has a row in the tuning log (same dataset, model,
encoding and params, same `--quick` flag and row counts) takes its scores from the log instead of being
fitted again; fits are deterministic with seed 42. Only new cells are fitted and logged (new `run_id`),
and the best cell is picked over the whole grid with the usual rule. If the winner was not fitted in this
run, only that cell is refitted (hgb and xgb with its logged `best_iter`) to get the preds, model file,
importance and results row. A logged row that lacks a score or `best_iter` is refitted, not reused.
Every cell prints `reused` or `fitted`. Without the flag nothing is reused. Use it after changing a grid.
`ctrl_rf` and `pca_rf` take rf's best params from the same run if rf runs with them, else from the best
cell of rf's current grid in the log (latest row of each cell).

Outputs of `train.py`: `pipeline/datasets/favorita/results/<prefix>_tuning_log.csv`, `<prefix>_results.csv`,
`<prefix>_<model>_importance.csv`, `pipeline/datasets/favorita/preds/<prefix>_<model>_val.parquet`,
`pipeline/datasets/favorita/models/<prefix>_<model>.joblib`.
Test rows are never read; only the future `final_test.py` may use them.
