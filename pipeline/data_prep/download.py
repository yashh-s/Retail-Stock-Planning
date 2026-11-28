"""Download one daily (1D) dataset from autogluon/fev_datasets into pipeline/datasets/<dataset>/raw/.

Run from the repo root:
    python -m pipeline.data_prep.download                  # Dataset 1: Favorita (default)
                                                           #   -> pipeline/datasets/favorita/raw/favorita_stores_1D.parquet
    python -m pipeline.data_prep.download m5_1D            # Dataset 2: M5 subset
                                                           #   -> pipeline/datasets/m5/raw/m5_1D.parquet
    python -m pipeline.data_prep.download m5_1D --peek     # M5: schema + 20 series only

Full M5 is 30,490 series (3,049 items x 10 stores), ~47.6M rows, too big to turn into pandas
whole. So we pick the subset FIRST and convert only those series.

M5 subset = all 10 stores x N_ITEMS items (default 300 -> 3,000 series):
  1. ratio: each category (FOODS, HOBBIES, HOUSEHOLD) gets items in proportion to its size
     in full M5 (1,437 / 565 / 1,047 items -> 141 / 56 / 103), so the mix matches real M5.
  2. rate per item = units sold / store-days on sale, over DEV days only (before the test
     start), summed over its 10 stores. The test period never decides which items we keep.
  3. ruler: within each category, sort items by rate and take its share at evenly spaced
     ranks, so busy, middle and slow sellers all appear in their real proportions.
  Chosen items -> pipeline/datasets/m5/results/m5_subset_items.csv (small, committed, for the report).
  Scale up later by changing N_ITEMS only.
"""
import sys
import numpy as np
import pandas as pd
from datasets import load_dataset

from pipeline import paths

REPO = "autogluon/fev_datasets"
N_ITEMS = 300            # total items; each is kept in all 10 stores


def m5_subset_ids(ds, n_items=N_ITEMS):
    # Common timeline: every M5 series ends on the same day; the longest one has all T days.
    end = max(ts[-1] for ts in ds.select_columns(["timestamp"]).iter(batch_size=5000)
              for ts in ts["timestamp"])
    T = max(len(ts) for b in ds.select_columns(["timestamp"]).iter(batch_size=5000) for ts in b["timestamp"])
    test_start = pd.Timestamp(end) - pd.Timedelta(days=round(0.10 * T) - 1)   # same rule as split.py

    rows = []
    for b in ds.select_columns(["id", "item_id", "cat_id", "timestamp", "target"]).iter(batch_size=2000):
        for sid, item, cat, ts, y in zip(b["id"], b["item_id"], b["cat_id"], b["timestamp"], b["target"]):
            dev = pd.DatetimeIndex(ts) < test_start
            rows.append((sid, item, cat, float(np.nansum(np.asarray(y, float)[dev])), int(dev.sum())))
    s = pd.DataFrame(rows, columns=["id", "item_id", "cat_id", "dev_units", "dev_days"])

    items = s.groupby(["cat_id", "item_id"], as_index=False)[["dev_units", "dev_days"]].sum()
    items = items[items["dev_days"] > 0]                           # launched in test: no dev history
    items["rate"] = items["dev_units"] / items["dev_days"]         # units per store-day on sale

    # ratio: share of n_items per category, in proportion to its item count in full M5
    n_cat = s.groupby("cat_id")["item_id"].nunique()
    share = (n_cat / n_cat.sum() * n_items).round().astype(int)

    picked = []
    for cat, g in items.groupby("cat_id"):
        g = g.sort_values("rate", ascending=False).reset_index(drop=True)
        pos = np.linspace(0, len(g) - 1, share[cat]).round().astype(int)
        picked.append(g.iloc[pos].assign(rank=pos + 1, n_in_cat=len(g)))
    picked = pd.concat(picked, ignore_index=True)
    ids = s.loc[s["item_id"].isin(picked["item_id"]), "id"]
    return set(ids), picked, str(test_start.date()), T


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "favorita_stores_1D"

    ds = load_dataset(REPO, name, split="train")    # downloads + caches (Arrow on disk, not in RAM)
    print(ds)                                       # columns + number of series

    if "--peek" in sys.argv:
        print(ds.features)
        out = paths.raw(name) / f"{name}_peek.parquet"
        ds.select(range(20)).to_pandas().to_parquet(out)
        print(f"Saved 20 of {len(ds)} series to {out}")
    elif name == "m5_1D":
        ids, picked, test_start, T = m5_subset_ids(ds)
        picked.round(4).to_csv(paths.results(name) / "m5_subset_items.csv", index=False)
        keep = [i for i, sid in enumerate(ds["id"]) if sid in ids]
        out = paths.raw(name) / f"{name}.parquet"
        ds.select(keep).to_pandas().to_parquet(out)
        print(f"T = {T} days, dev = before {test_start}")
        print(picked.groupby("cat_id")["rate"].describe()[["count", "min", "50%", "max"]].round(3))
        print(f"Saved {len(keep)} of {len(ds)} series to {out}")
    else:
        out = paths.raw(name) / f"{name}.parquet"
        ds.to_pandas().to_parquet(out)              # save a plain copy for everyone
        print(f"Saved {len(ds)} series (rows) to {out}")
