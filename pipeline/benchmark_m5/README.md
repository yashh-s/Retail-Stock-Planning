# pipeline/benchmark_m5: the model benchmark, able to run on both datasets

A copy of `pipeline/benchmark/` (Saharsh's code at commit d2a33c3) with the changes needed to run it on M5
(`--dataset m5_v1`). The original `pipeline/benchmark/` is not touched. Differences from the original, all
no-ops for Favorita:

| File | Change |
|---|---|
| `config.py` | `use(dataset)` points OUT_DIR / PREDS_DIR / MODELS_DIR at `pipeline/datasets/<prefix>/`; new `m5_v1` entry (file, prefix `m5`, `onehot_ok` False, 10 `pca_cols`, `meta_cols`); `meta_cols` added to the Favorita entries |
| `train.py`, `stock_kscan.py`, `stock_quantile.py`, `pca_scree.py`, `final_test.py` | call `config.use(args.dataset)`, read the folders as `config.X`; M5 expected row counts |
| `registry.py` | `fit_hgb`: a category with more than 255 labels (M5 `item_id`, 300) goes in as integer codes; the saved model is then a pipeline (codes step + HistGB). Favorita has no such column |
| `final_test.py`, `check_app_files.py` | `series_meta.csv` columns come from the dataset's `meta_cols` (M5: store_id, state_id, item_id, dept_id, cat_id) |
| all files | imports point at `pipeline.benchmark_m5` |

Checked: on Favorita the folders are the same and the published `final_models/favorita` still passes
`check_app_files`; on M5 the whole chain was rehearsed on 150 series with small grids (see the end of this file).
Analysis A (ablation) lives in `pipeline/analysis/ablation.py` and uses this folder.


Scripts for the model benchmark. They import Team A's modules from `pipeline/data_prep/`
(`from pipeline.data_prep import features, metrics`) and do not change them. Run them **from the repo root**
as modules: `python -m pipeline.benchmark_m5.<file>`.
Outputs go to the dataset's own folder, `pipeline/datasets/<dataset>/` (`results/`, `preds/`, `models/`; `--dataset favorita_v1`
or `m5_v1`; every script calls `config.use(dataset)`, paths come from `pipeline/paths.py`). Setup: `requirements.txt` (Python 3.11 or 3.12). XGBoost uses a GPU if present, otherwise the CPU.

| File | What it does |
|---|---|
| `config.py` | Paths, `random_state=42`, dataset table, `load`, `feature_columns`, `rows`. Test rows are blocked unless `allow_test=True` (only the future `final_test.py`). |
| `pca_block.py` | `PCAFeatures` transformer: impute (train median), log1p, standardise, PCA on the sales-level block; other columns pass through. `python -m pipeline.benchmark_m5.pca_block` runs a synthetic self-test. |
| `check_env.py` | Library versions, GPU, tiny XGBoost test on cuda and cpu. Writes `env.json`. |
| `pca_scree.py` | Scree plot, loadings, block correlation and K at 80/90/95% on TRAIN rows, log1p vs raw. Use it to choose the number of components. |
| `registry.py` | One entry per model (encoding, param grid, builder, optional `depends_on`). Add a model here; `train.py` needs no change. |
| `train.py` | Tunes the registered models on the val split and keeps the best of each (rf, pca_rf). Writes the tuning log, results, predictions, saved model and importances. |

## Run order

1. `python -m pipeline.benchmark_m5.check_env`
2. `python -m pipeline.benchmark_m5.pca_scree --dataset favorita_v1`

3. `python -m pipeline.benchmark_m5.train --dataset favorita_v1 --models rf pca_rf`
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

## M5 (Dataset 2): full run order

Same scripts, `--dataset m5_v1`. Everything below was rehearsed end to end on 150 M5 series with small grids
(all 9 models, k-scan, quantile models, ablation, final_test --dry-run, check_app_files: OK). M5 changes, all
no-ops for Favorita: `config.use()` per dataset, the `m5_v1` entry (pca_cols = 10 columns, meta_cols for the app),
M5 expected row counts, and HistGB passing a category with more than 255 labels (M5 `item_id`, 300) as integer
codes inside the saved model. Approximate times assume an i9 + GPU; M5 has ~1.9x Favorita's training rows.

```
git pull
# 0. M5 data (about 5 min; the HF download is ~84 MB)
python -m pipeline.data_prep.download m5_1D
python -m pipeline.data_prep.prepare m5
python -m pipeline.data_prep.split m5
python -m pipeline.data_prep.features m5
python -m pipeline.data_prep.baselines m5
# 1. PCA scree (seconds)
python -m pipeline.benchmark_m5.pca_scree --dataset m5_v1
# 2. models, one call at a time (they share the tuning log and results file: never run two at once)
python -m pipeline.benchmark_m5.train --dataset m5_v1 --models rf ctrl_rf pca_rf dt      # ~30 min
python -m pipeline.benchmark_m5.train --dataset m5_v1 --models xgb ctrl_xgb pca_xgb      # GPU, ~15 min
python -m pipeline.benchmark_m5.train --dataset m5_v1 --models hgb                       # ~1.5 h
python -m pipeline.benchmark_m5.train --dataset m5_v1 --models ada                       # slowest, ~3-4 h: start it last
# 3. stocking (rerun the k-scan after every train run that adds a model; final_test needs a row per winner)
python -m pipeline.benchmark_m5.stock_kscan --dataset m5_v1
python -m pipeline.benchmark_m5.stock_quantile --dataset m5_v1                           # GPU, 9 fits
# 4. Analysis A (ablation): needs rf and xgb results; also for Favorita
python -m pipeline.analysis.ablation --dataset m5_v1
python -m pipeline.analysis.ablation --dataset favorita_v1
# 5. the single test run
python -m pipeline.benchmark_m5.final_test --dataset m5_v1 --dry-run
python -m pipeline.benchmark_m5.check_app_files final_models/m5/_dryrun
python -m pipeline.benchmark_m5.final_test --dataset m5_v1 --confirm-test                # ONCE
python -m pipeline.benchmark_m5.check_app_files final_models/m5
```
Expected M5 row counts (train.py warns if they differ): train 3,291,037, val 543,761, headline 533,344.
M5 is intermittent demand (70% of series): a pure `reg:absoluteerror` / `absolute_error` model may predict about 0
everywhere (val WAPE = 1.0). That is a real result, not a bug; the grid still contains it, the best cell wins.
Ablation output: `pipeline/datasets/<dataset>/results/<prefix>_ablation.csv`, `_ablation.png`, `_ablation_log.csv`;
its last cumulative step reproduces the logged rf WAPE exactly (`diff +0.0e+00`, checked in the rehearsal); xgb on a GPU
may differ in the 4th decimal (GPU histogram sums are not bit-reproducible).
