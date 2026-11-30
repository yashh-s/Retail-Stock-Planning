Refit final models, k table and final test predictions loaded by the app.

Per dataset (`favorita/`, `m5/`) the app reads: `policy_test_preds.parquet`, `features_test.parquet`,
`model_test_yhat.parquet`, `series_meta.csv`, `test_scores.csv`, `k_table.csv`, `k_curves.csv`, `results.csv`,
`split_summary.json`, `manifest.json`, `xgb.joblib`, `importance/*.csv` and `ablation.csv`.

`ablation.csv` is a copy of `pipeline/datasets/<ds>/results/<ds>_ablation.csv`
(columns: step, kind, model, n_features, WAPE, delta_WAPE, WAPE_all, NSC_3to1, MAE, K, fit_s, device, best_iter,
params, features). Copy it again whenever the ablation is re-run.
