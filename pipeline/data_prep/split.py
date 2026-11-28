"""Split the clean long table by TIME into train / val / test, and mark which rows are valid.

Run from the repo root:   python -m pipeline.data_prep.split            # Favorita (default)
                          python -m pipeline.data_prep.split m5
Input:   pipeline/datasets/<name>/interim/<name>_long.parquet     (from prepare.py)
Output:  pipeline/datasets/<name>/interim/<name>_split.parquet    (same rows + 'split' and 'valid' columns)
         pipeline/datasets/<name>/results/<name>_split_summary.json  (numbers the report needs)

Rules (problem statement §4):
  T       = number of days in the timeline
  n_test  = round(0.10 * T) days, ending at the latest date      -> 'test'  (used ONCE, Nov 26)
  n_val   = same length, the block just before test              -> 'val'   (tuning)
  rest                                                           -> 'train'

A row is NOT valid (a fake zero, skipped in training and scoring) if:
  0. the date is a chain-wide closure day (Favorita: Dec 25 + Jan 1; M5: Dec 25)
  1. the date is before the series' first sale in the dev period (store not open / product not yet recorded)
  2. the store sold nothing at all that day (store closed)
  3. the chain_group's chain-wide total (all stores) stays below 10% of its normal level for 7+ days
     in a row: Favorita family not recorded, M5 item off the shelves everywhere
     ("normal" = median of its non-zero daily totals in dev data)
Dataset-specific names and dates come from pipeline/data_prep/config.py.
"""
import json
import sys
import pandas as pd
from pipeline import paths
from pipeline.data_prep import config

MIN_GAP_DAYS = 7          # rule 3: how long a chain-wide family gap must last
LOW_SHARE = 0.10          # rule 3: gap = chain total below this share of the family's normal level


def make_split(df: pd.DataFrame, n_val: int | None = None) -> tuple[pd.DataFrame, dict]:
    dates = pd.Series(sorted(df["date"].unique()))
    T = len(dates)
    n_test = round(0.10 * T)
    n_val = n_val or n_test
    test_start = dates[T - n_test]
    val_start = dates[T - n_test - n_val]

    df["split"] = "train"
    df.loc[df["date"] >= val_start, "split"] = "val"
    df.loc[df["date"] >= test_start, "split"] = "test"
    df["split"] = df["split"].astype("category")

    info = {"T": T, "n_test": n_test, "n_val": n_val,
            "train_start": str(dates[0].date()), "train_end": str(dates[T - n_test - n_val - 1].date()),
            "val_start": str(val_start.date()), "val_end": str(dates[T - n_test - 1].date()),
            "test_start": str(test_start.date()), "test_end": str(dates[T - 1].date())}
    return df, info


def add_valid(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    dev = df["split"] != "test"
    store, grp = cfg["store"], cfg["chain_group"]

    # rule 0: chain-wide closure days
    rule0 = df["date"].dt.strftime("%m-%d").isin(cfg["closed_days"])

    # rule 1: before the series' first sale (looked up in dev data only, never in test)
    first_sale = df[dev & (df["y"] > 0)].groupby("series_id", observed=True)["date"].min()
    rule1 = df["date"] < df["series_id"].map(first_sale).astype("datetime64[ns]")

    # rule 2: store total that day is exactly 0
    store_total = df.groupby([store, "date"], observed=True)["y"].transform("sum")
    rule2 = store_total == 0

    # rule 3: chain_group's chain-wide total < LOW_SHARE x its normal level for MIN_GAP_DAYS+ days in a row.
    #         Catches full gaps (total 0) AND partial ones (a few stores still recording a trickle).
    #         Closure days (rule 0) are left out, so Dec 25 never starts or extends a gap.
    fam = (df[~rule0].groupby([grp, "date"], observed=True)["y"].sum().reset_index()
           .sort_values([grp, "date"]))
    test_start = df.loc[~dev, "date"].min()
    dev_fam = fam[fam["date"] < test_start]                                              # dev data only
    normal = dev_fam[dev_fam["y"] > 0].groupby(grp, observed=True)["y"].median()
    fam["low"] = fam["y"] < LOW_SHARE * fam[grp].map(normal).astype(float)
    run_id = (fam["low"] != fam.groupby(grp, observed=True)["low"].shift()).cumsum()  # new id at each flip
    fam["run_len"] = fam.groupby(run_id)["low"].transform("size")
    gap = fam.loc[fam["low"] & (fam["run_len"] >= MIN_GAP_DAYS), [grp, "date"]].assign(gap=True)
    rule3 = df[[grp, "date"]].merge(gap, on=[grp, "date"], how="left")["gap"].eq(True).to_numpy()
    rule3 = pd.Series(rule3, index=df.index)

    df["valid"] = ~(rule0 | rule1 | rule2 | rule3)
    df.attrs["rule_counts"] = {"rule0_closed_day": int(rule0.sum()), "rule1_before_first_sale": int(rule1.sum()),
                               "rule2_store_closed": int(rule2.sum()), "rule3_chain_gap": int(rule3.sum())}
    return df


if __name__ == "__main__":
    cfg = config.get(sys.argv[1] if len(sys.argv) > 1 else "favorita")
    name = cfg["name"]
    df = pd.read_parquet(paths.interim(name) / f"{name}_long.parquet")
    df, info = make_split(df)
    df = add_valid(df, cfg)

    rows = df.groupby("split", observed=True)["valid"].agg(rows="size", valid="sum")
    dev_valid = df[(df["split"] != "test") & df["valid"]].groupby("series_id", observed=True).size()
    excluded = sorted(set(df["series_id"].unique()) - set(dev_valid.index))
    info |= {"rows_by_split": rows.astype(int).to_dict("index"),
             "invalid_by_rule": df.attrs["rule_counts"],
             "n_series": int(df["series_id"].nunique()),
             "n_series_excluded": len(excluded), "excluded_series": [str(s) for s in excluded]}

    df.to_parquet(paths.interim(name) / f"{name}_split.parquet", index=False)
    with open(paths.results(name) / f"{name}_split_summary.json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))
