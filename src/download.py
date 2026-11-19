"""Download one daily (1D) dataset from autogluon/fev_datasets into data/raw/.

Run from the repo root:
    python src/download.py                      # Dataset 1: Favorita (default)
    python src/download.py m5_1D                # Dataset 2 (later; we'll filter to one store)
"""
import sys
from pathlib import Path
from datasets import load_dataset

REPO = "autogluon/fev_datasets"
name = sys.argv[1] if len(sys.argv) > 1 else "favorita_stores_1D"
out = Path("data/raw") / f"{name}.parquet"

ds = load_dataset(REPO, name, split="train")    # downloads + caches
print("Columns:", ds.column_names)
ds.to_pandas().to_parquet(out)                  # save a plain copy for everyone
print(f"Saved {len(ds)} series (rows) to {out}")
