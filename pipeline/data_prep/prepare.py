"""Turn a raw fev dataset (one row per series, list columns) into a clean long table:
one row per (series, day), numbers as float32, text as category, contract column names.

Run from the repo root:   python -m pipeline.data_prep.prepare favorita      (default)
                          python -m pipeline.data_prep.prepare m5
Input:                    pipeline/datasets/<name>/raw/<raw name>.parquet
Output:                   pipeline/datasets/<name>/interim/<name>_long.parquet

Series may have different lengths (M5 series start at their first sale); each keeps its own days.
"""
import sys
import numpy as np
import pandas as pd
from pipeline import paths
from pipeline.data_prep import config


def prepare(name: str) -> pd.DataFrame:
    cfg = config.get(name)
    df = pd.read_parquet(paths.raw(name) / f"{cfg['raw']}.parquet")

    # 1. Explode: list columns (one value per day) are glued end to end; single-value columns
    #    are repeated once per day of their series. Same result as df.explode, far less memory.
    list_cols = [c for c in df.columns if isinstance(df[c].iloc[0], np.ndarray)]
    n_days = df[list_cols[0]].map(len).to_numpy()
    long = pd.DataFrame({c: np.repeat(df[c].to_numpy(), n_days) for c in df.columns if c not in list_cols})
    for c in list_cols:
        long[c] = np.concatenate(df[c].to_numpy())

    # 2. Types: dates as datetime, numbers as float32, true/false stays bool, text lists stay text
    long["timestamp"] = pd.to_datetime(long["timestamp"]).astype("datetime64[ns]")
    for c in list_cols:
        if c != "timestamp" and long[c].dtype.kind in "iuf":
            long[c] = long[c].astype("float32")

    # 3. Single-value text -> category (small lookup table instead of repeated strings)
    for c in long.columns:
        if long[c].dtype == object and c not in list_cols:
            long[c] = long[c].astype("category")

    # 4. Contract names, list columns in their raw order
    long = long[["id"] + list_cols + [c for c in long.columns if c not in list_cols and c != "id"]]
    return long.rename(columns={"id": "series_id", "timestamp": "date", cfg["target"]: "y"})


if __name__ == "__main__":
    name = config.get(sys.argv[1] if len(sys.argv) > 1 else "favorita")["name"]
    long = prepare(name)
    out = paths.interim(name) / f"{name}_long.parquet"
    long.to_parquet(out, index=False)
    print(long.shape, f"{long.memory_usage(deep=True).sum() / 1e9:.2f} GB ->", out)
    print(long.dtypes.to_string())
