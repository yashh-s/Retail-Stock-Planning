# Retail Stock Planning (ML course project, Topic 3)

Predict daily sales `yhat` and a stocking quantity `q` per series, using only data up to t - 14.

## Setup (Windows, Python 3.10)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/download.py        # -> data/raw/favorita_stores_1D.parquet
```

## Layout
- `data/raw/` downloaded data (git-ignored, never edited)
- `data/interim/` cleaned long table, one row per (series, day) (git-ignored)
- `data/features/` `<dataset>_features_v0.parquet`, `_v1` (git-ignored)
- `src/` `split.py`, `metrics.py`, `features.py`, `train.py`, `download.py`
- `models/` `<dataset>_<model>.joblib` (git-ignored)
- `preds/` `<dataset>_<model>_<split>.csv` (columns: series_id, date, y, yhat, q, model, split)
- `app/app.py` Streamlit UI
- `notebooks/` exploration only; nothing imports from here
- `report/` plots, tables, final report
