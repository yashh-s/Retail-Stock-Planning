# Stock Planner App

Multi-page Streamlit + Plotly dashboard for 14-day-ahead retail demand forecasting and stocking decisions.

## Run

From the repository root:

```powershell
.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

## Required files

The app reads only `final_models/<dataset>/` (`favorita` and optionally `m5`):
- `policy_test_preds.parquet`
- `features_test.parquet`
- `model_test_yhat.parquet`
- `series_meta.csv`
- `test_scores.csv`
- `k_table.csv`
- `k_curves.csv`
- `results.csv`
- `split_summary.json`
- `manifest.json`
- `xgb.joblib`
- `importance/*.csv`
- `ablation.csv` (optional)
