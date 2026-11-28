"""Shared settings and row helpers for the model-benchmarking scripts in pipeline/benchmark/.

Not run directly; the other scripts do `from pipeline.benchmark import config`.
All paths come from pipeline/paths.py (built from the repo root), and Team A's modules are
imported as `from pipeline.data_prep import features, metrics`. Run the scripts from the repo
root with `python -m pipeline.benchmark.<script>`.

The benchmark runs on Favorita only (the DATASETS table below), so its outputs go to
pipeline/datasets/favorita/{results,preds,models}/.
"""
import pandas as pd

from pipeline import paths

OUT_DIR = paths.results("favorita")         # tuning logs, results, importances, k-scan ...
PREDS_DIR = paths.preds("favorita")         # <prefix>_<model>_val.parquet
MODELS_DIR = paths.models("favorita")       # <prefix>_<model>.joblib
RANDOM_STATE = 42

# Columns that are never model inputs
NON_FEATURES = ["series_id", "date", "split", "valid", "y"]

# pca_cols = the continuous sales-level block that goes through PCA.
# lag_364, days_since_last_sale, last_active_level, calendar, promo, holiday and all
# categories stay OUTSIDE the PCA.
DATASETS = {
    "favorita_v1": {"file": paths.features("favorita") / "favorita_features_v1.parquet", "prefix": "favorita",
                    "onehot_ok": True,
                    "pca_cols": ["lag_14", "lag_21", "lag_28", "lag_35",
                                 "roll_mean_14_28", "roll_std_14_28", "roll_mean_14_90",
                                 "store_lag_14", "cityfam_lag_14"]},
    "favorita_v0": {"file": paths.features("favorita") / "favorita_features_v0.parquet", "prefix": "favorita_v0",
                    "onehot_ok": True, "pca_cols": None},
}


def load(name, columns=None, filters=None):
    """Read a feature table (optionally only some columns). Prints the shape.

    filters (pyarrow style, e.g. [("split", "==", "train")]) skips other rows while reading,
    so rows that must stay untouched are never even loaded into memory.
    """
    df = pd.read_parquet(DATASETS[name]["file"], columns=columns, filters=filters)
    print(f"loaded {name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def feature_columns(df):
    # Everything except the bookkeeping columns, so new feature tables flow in unchanged
    return [c for c in df.columns if c not in NON_FEATURES]


def rows(df, split, allow_test=False):
    """Rows of one split that are valid (not a fake zero)."""
    if split == "test" and not allow_test:
        raise RuntimeError("test rows are only read by final_test.py")
    return df[(df["split"] == split) & df["valid"]]
