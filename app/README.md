# Stock Planner App

Multi-page Streamlit + Plotly dashboard for 14-day-ahead retail demand forecasting and stocking decisions.
It serves two datasets, **Favorita** and **M5 (Walmart)**; switch between them with the sidebar Dataset control.

## Run

From the repository root (imports are `app.core...`, so the root must be the working directory):

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Settings live in the root `.streamlit/config.toml`: `headless = true`, no usage stats, and
`fileWatcherType = "none"` (the WSL polling watcher is slow). Because nothing watches the files, **restart
`streamlit run` after any code change**; the browser's Rerun does not pick up edited code.

## Required files (data and model contract)

The app reads only `final_models/<dataset>/` for `favorita` and `m5`:

- `policy_test_preds.parquet` (series_id, date, y, yhat, q_1to1, q_3to1, q_9to1, in_baseline)
- `features_test.parquet`
- `model_test_yhat.parquet` (one float column per model; the Explorer "Compare models" view lists these)
- `series_meta.csv`
- `test_scores.csv`
- `k_table.csv`
- `k_curves.csv`
- `results.csv`
- `split_summary.json`
- `manifest.json`
- `xgb.joblib`
- `importance/*.csv`
- `ablation.csv`: copy of `pipeline/datasets/<ds>/results/<ds>_ablation.csv` (columns `step, kind, model,
  n_features, WAPE, delta_WAPE, WAPE_all, NSC_3to1, MAE, K, fit_s, device, best_iter, params, features`).
  The Ablation page reads these columns by name. Optional: the page falls back to `results.csv` without it.

Refresh `ablation.csv` whenever the ablation is re-run:

```powershell
copy pipeline\datasets\favorita\results\favorita_ablation.csv final_models\favorita\ablation.csv
copy pipeline\datasets\m5\results\m5_ablation.csv final_models\m5\ablation.csv
```

## Checks (scripts, run by hand from the repository root)

```powershell
python -m app.tests.check_numbers   # live model, planner maths and explain_row against the saved numbers
python -m app.tests.smoke_test      # every page x dataset runs without an exception
```
