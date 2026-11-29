"""Shared settings and row helpers for the model-benchmarking scripts in pipeline/benchmark_m5/.

Not run directly; the other scripts do `from pipeline.benchmark_m5 import config`.
All paths come from pipeline/paths.py (built from the repo root), and Team A's modules are
imported as `from pipeline.data_prep import features, metrics`. Run the scripts from the repo
root with `python -m pipeline.benchmark_m5.<script>`.

The benchmark runs on the datasets in the DATASETS table below. Each script calls use(<dataset>) right after
parsing its arguments, which points OUT_DIR / PREDS_DIR / MODELS_DIR at pipeline/datasets/<prefix>/
(favorita_v1 -> favorita/, m5_v1 -> m5/). The defaults below are Favorita's, as before.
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
                                 "store_lag_14", "cityfam_lag_14"],
                    # series_meta.csv for the app: one row per series with its labels
                    "meta_cols": ["series_id", "store_nbr", "family", "city", "type", "cluster"]},
    "favorita_v0": {"file": paths.features("favorita") / "favorita_features_v0.parquet", "prefix": "favorita_v0",
                    "onehot_ok": True, "pca_cols": None,
                    "meta_cols": ["series_id", "store_nbr", "family", "city", "type", "cluster"]},
    # Dataset 2: Walmart M5 subset (300 items x 10 stores). Team A's table, inputs = features.FEATURES_V1_M5.
    # onehot_ok False: item_id alone has 300 labels (346 one-hot columns).
    # pca_cols = the same kind of block as Favorita's: lags 14-35, the rolling stats and the sales aggregates
    # (10 columns; M5 has three aggregates). sell_price, price_chg_4w, snap, events stay outside the PCA.
    "m5_v1": {"file": paths.features("m5") / "m5_features_v1.parquet", "prefix": "m5",
              "onehot_ok": False,
              "pca_cols": ["lag_14", "lag_21", "lag_28", "lag_35",
                           "roll_mean_14_28", "roll_std_14_28", "roll_mean_14_90",
                           "store_lag_14", "item_lag_14", "deptstore_lag_14"],
              "meta_cols": ["series_id", "store_id", "state_id", "item_id", "dept_id", "cat_id"]},
}


def use(name):
    """Point OUT_DIR, PREDS_DIR and MODELS_DIR at the dataset's own folders (pipeline/datasets/<prefix>/).
    Every script calls this right after parsing --dataset; scripts read the folders as config.X afterwards."""
    global OUT_DIR, PREDS_DIR, MODELS_DIR
    prefix = DATASETS[name]["prefix"]
    OUT_DIR, PREDS_DIR, MODELS_DIR = paths.results(prefix), paths.preds(prefix), paths.models(prefix)
    return DATASETS[name]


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
