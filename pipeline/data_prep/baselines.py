"""Baseline forecasts: the bar every real model must beat. No learning involved.

  naive14 : yhat = lag_14                                  (same weekday, 2 weeks ago)
  wkmean4 : yhat = mean of lag_14, lag_21, lag_28, lag_35  (last 4 same weekdays)

Lags that land on an invalid day (fake zero) are treated as missing; wkmean4 averages
only the real ones. Both baselines are scored on the SAME rows (both predictions present),
so the comparison is fair. q = yhat (stock what you expect to sell).

Run from the repo root:   python -m pipeline.data_prep.baselines            (val only; test runs once, Nov 26)
Output:  pipeline/datasets/<name>/preds/<name>_<model>_<split>.parquet   (contract columns + valid)
         pipeline/datasets/<name>/results/<name>_scores.csv              (one row per model and split)
"""
import sys
import pandas as pd
from pipeline import paths
from pipeline.data_prep.metrics import score

LAGS = [14, 21, 28, 35]


def add_lags(df):
    df = df.sort_values(["series_id", "date"])
    g = df.groupby("series_id", observed=True)
    for k in LAGS:
        lag, lag_row_valid = g["y"].shift(k), g["valid"].shift(k)
        df[f"lag_{k}"] = lag.where(lag_row_valid == True)      # fake zero -> missing
    return df


def baselines(df):
    df["naive14"] = df["lag_14"]
    df["wkmean4"] = df[[f"lag_{k}" for k in LAGS]].mean(axis=1, skipna=True)   # mean of the real lags
    return df.dropna(subset=["naive14", "wkmean4"])                            # same rows for both


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "favorita"
    split = sys.argv[2] if len(sys.argv) > 2 else "val"
    df = pd.read_parquet(paths.interim(name) / f"{name}_split.parquet",
                         columns=["series_id", "date", "y", "split", "valid"])
    df = baselines(add_lags(df))
    df = df[df["split"] == split]

    rows = []
    for model in ["naive14", "wkmean4"]:
        p = df[["series_id", "date", "y", "split", "valid"]].assign(
            yhat=df[model], q=df[model], model=model)
        p = p[["series_id", "date", "y", "yhat", "q", "model", "split", "valid"]]
        p.to_parquet(paths.preds(name) / f"{name}_{model}_{split}.parquet", index=False)
        rows.append({"model": model, "split": split, **score(p).round(4).to_dict()})

    out = paths.results(name) / f"{name}_scores.csv"
    new = pd.DataFrame(rows)
    try:                                        # keep other models' rows, replace these
        old = pd.read_csv(out)
        new = pd.concat([old[~(old.model.isin(new.model) & (old.split == split))], new])
    except FileNotFoundError:
        pass
    new.to_csv(out, index=False)
    print(new.to_string(index=False))
