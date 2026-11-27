"""Shared settings and row helpers for the model-benchmarking scripts in src/models/.

Not run directly; the other scripts do `import config`.
All paths are built from the repo root, so the scripts work from any working directory.
Importing this module also puts src/ on sys.path, so `import features as F` and
`import metrics` (Team A's scripts) work from inside src/models/.

Outputs of the benchmarking scripts go to report/bench/.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))            # lets scripts in src/models import Team A's modules

OUT_DIR = ROOT / "report" / "bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

# Columns that are never model inputs
NON_FEATURES = ["series_id", "date", "split", "valid", "y"]

# pca_cols = the continuous sales-level block that goes through PCA.
# lag_364, days_since_last_sale, last_active_level, calendar, promo, holiday and all
# categories stay OUTSIDE the PCA.
DATASETS = {
    "favorita_v1": {"file": "data/features/favorita_features_v1.parquet", "prefix": "favorita",
                    "onehot_ok": True,
                    "pca_cols": ["lag_14", "lag_21", "lag_28", "lag_35",
                                 "roll_mean_14_28", "roll_std_14_28", "roll_mean_14_90",
                                 "store_lag_14", "cityfam_lag_14"]},
    "favorita_v0": {"file": "data/features/favorita_features_v0.parquet", "prefix": "favorita_v0",
                    "onehot_ok": True, "pca_cols": None},
}


def load(name, columns=None, filters=None):
    """Read a feature table (optionally only some columns). Prints the shape.

    filters (pyarrow style, e.g. [("split", "==", "train")]) skips other rows while reading,
    so rows that must stay untouched are never even loaded into memory.
    """
    df = pd.read_parquet(ROOT / DATASETS[name]["file"], columns=columns, filters=filters)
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
