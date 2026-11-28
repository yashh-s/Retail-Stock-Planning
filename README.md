# Retail Stock Planning (ML course project, Topic 3)

Predict daily sales `yhat` and a stocking quantity `q` per series, using only data up to t - 14.

## Setup (Python 3.11 or 3.12 recommended)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate        # Linux / macOS
pip install -r requirements.txt
python -m pipeline.data_prep.download   # -> pipeline/datasets/favorita/raw/favorita_stores_1D.parquet
```
Run every script **from the repo root** as a module (`python -m pipeline.<package>.<script>`), never as
`python path/to/script.py`.

## Layout
```
ml_project/
  app/            Streamlit UI; reads only final_models/
  final_models/   refit final models, k table and final test predictions loaded by the app
  pipeline/
    paths.py      every folder of the project in one place (scripts never hard-code a path)
    data_prep/    one pipeline for both datasets (favorita, m5): download, prepare, split, features,
                  metrics, baselines; dataset table in config.py
    benchmark/    model benchmark: train, registry, PCA block, stock k-scan and quantile models (see its README)
    notebooks/    exploration only; nothing imports from here
    report/       written docs only (decision log, column audit, metrics PDF)
    datasets/
      favorita/   raw/ interim/ features/ preds/ models/ results/
      m5/         raw/ interim/ features/ preds/ models/ results/
```
Inside `pipeline/datasets/<dataset>/` (`<dataset>` = first token of a dataset name before `_`:
`favorita_v1`, `favorita_stores_1D` -> `favorita`; `m5_1D` -> `m5`):
- `raw/` downloaded data (git-ignored, never edited)
- `interim/` `<dataset>_long.parquet`, `<dataset>_split.parquet` (git-ignored)
- `features/` `<dataset>_features_v0.parquet`, `_v1` (git-ignored)
- `preds/` `<dataset>_<model>_<split>.parquet` (columns: series_id, date, y, yhat, q, model, split, valid; git-ignored)
- `models/` `<dataset>_<model>.joblib` (git-ignored)
- `results/` scores, split summaries, tuning logs, k-scan tables and plots (tracked, except `*quick*` files)

## Run order (data preparation)
```
python -m pipeline.data_prep.download            # or: ... download m5_1D
python -m pipeline.data_prep.prepare favorita    # or: m5
python -m pipeline.data_prep.split favorita
python -m pipeline.data_prep.features            # Favorita v0 and v1
python -m pipeline.data_prep.baselines favorita
```
Then the model benchmark: `pipeline/benchmark/README.md`.
