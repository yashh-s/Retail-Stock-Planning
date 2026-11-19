"""Turn a raw fev dataset (one row per series, list columns) into a clean long table:
one row per (series, day), numbers as float32, text as category, contract column names.

Run from the repo root:   python src/prepare.py               # Favorita (default)
Output:                   data/interim/<short name>_long.parquet
"""
import sys
import numpy as np
import pandas as pd

# Which raw column is the target (sales in units) in each dataset
TARGET = {"favorita_stores_1D": "sales", "m5_1D": "target"}
SHORT = {"favorita_stores_1D": "favorita", "m5_1D": "m5"}


def prepare(name: str) -> pd.DataFrame:
    df = pd.read_parquet(f"data/raw/{name}.parquet")

    # 1. Explode: every column whose cells hold a list unrolls into one row per day
    list_cols = [c for c in df.columns if isinstance(df[c].iloc[0], np.ndarray)]
    long = df.explode(list_cols, ignore_index=True)

    # 2. Numbers -> float32 (dates and text lists are left alone)
    for c in list_cols:
        if c == "timestamp":
            continue
        converted = pd.to_numeric(long[c], errors="coerce")      # text -> NaN
        if converted.notna().sum() == long[c].notna().sum():     # all values were numbers
            long[c] = converted.astype("float32")

    # 3. Text -> category (small lookup table instead of repeated strings)
    for c in long.columns:
        if long[c].dtype == object and c not in list_cols:
            long[c] = long[c].astype("category")
    long["id"] = long["id"].astype("category")

    # 4. Contract names
    return long.rename(columns={"id": "series_id", "timestamp": "date", TARGET[name]: "y"})


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "favorita_stores_1D"
    long = prepare(name)
    out = f"data/interim/{SHORT[name]}_long.parquet"
    long.to_parquet(out, index=False)
    print(long.shape, f"{long.memory_usage(deep=True).sum() / 1e9:.2f} GB ->", out)
    print(long.dtypes.to_string())
