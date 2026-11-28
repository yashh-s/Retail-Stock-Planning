"""Build the feature tables from the split table.

v0 = the smallest useful table (Handoff 1): lag_14, dow, store_nbr, family
v1 = the full table (Handoff 1b), chosen from EDA 4 (pipeline/notebooks/02_eda_features.ipynb,
     decisions in pipeline/report/decision_log.md)

Run from the repo root:   python -m pipeline.data_prep.features            # builds v0 and v1 for Favorita
Input:   pipeline/datasets/favorita/interim/favorita_split.parquet
Output:  pipeline/datasets/favorita/features/favorita_features_v0.parquet, favorita_features_v1.parquet

14-day rule: every sales-based feature uses data at or before t - 14 only.
Fake zeros (valid == False) never feed a feature: they are treated as missing (NaN).
"""
import sys
import pandas as pd
from pipeline import paths

LAGS = [14, 21, 28, 35, 364]


def build_features_v0(df):
    # 1. Sort so each series' days are in order (needed for shift)
    df = df.sort_values(["series_id", "date"])

    # 2. lag_14: sales 14 days earlier, within the same series only
    df["lag_14"] = df.groupby("series_id", observed=True)["y"].shift(14)

    #    If that earlier day was a fake zero (invalid: store closed, not open yet, family
    #    not recorded), the lag is not real information: make it missing instead of 0.
    lag_row_valid = df.groupby("series_id", observed=True)["valid"].shift(14)
    df["lag_14"] = df["lag_14"].where(lag_row_valid == True)

    # 3. dow: day of week, 0 = Monday ... 6 = Sunday (known in advance)
    df["dow"] = df["date"].dt.day_of_week

    # 4. Identity columns as labels, not quantities: "store 10" is a name, not an amount
    #    (stored as text "10", not 10: parquet only keeps text categories)
    df["store_nbr"] = df["store_nbr"].astype(int).astype(str).astype("category")
    df["family"] = df["family"].astype("category")

    # 5. Drop rows with no usable lag_14: each series' first 14 days, and rows whose lag is a fake zero
    df = df.dropna(subset=["lag_14"])

    # 6. Keep only what Team B needs, in the shared-contract order
    cols = ["series_id", "date", "split", "valid", "lag_14", "dow", "store_nbr", "family", "y"]
    return df[cols]


def build_features_v1(df):
    df = df.sort_values(["series_id", "date"]).reset_index(drop=True)
    g = lambda col: df.groupby("series_id", observed=True)[col]

    # Real sales only: fake zeros become NaN, so no lag/rolling/memory feature can read them
    df["y_real"] = df["y"].where(df["valid"])

    # G1 + G3 lags: sales k days earlier (same weekday for multiples of 7; 364 = same weekday last year)
    for k in LAGS:
        df[f"lag_{k}"] = g("y_real").shift(k)

    # G2 rolling stats over windows that END at t-14: shift by 14 first, then roll backwards
    base = g("y_real").shift(14)
    roll = lambda w, mp, fn: base.groupby(df["series_id"], observed=True).transform(
        lambda s: getattr(s.rolling(w, min_periods=mp), fn)())
    df["roll_mean_14_28"] = roll(15, 7, "mean")     # days t-28 .. t-14
    df["roll_std_14_28"] = roll(15, 7, "std")
    df["roll_mean_14_90"] = roll(77, 20, "mean")    # days t-90 .. t-14

    # G3 memory (for restarts), as of t-14
    sale_day = df["date"].where(df["y_real"] > 0)                       # dates with a real sale
    last_sale = sale_day.groupby(df["series_id"], observed=True).ffill()
    last_sale_14 = last_sale.groupby(df["series_id"], observed=True).shift(14)
    df["days_since_last_sale"] = (df["date"] - last_sale_14).dt.days
    nonzero = df["y_real"].where(df["y_real"] > 0)
    level = nonzero.groupby(df["series_id"], observed=True).transform(
        lambda s: s.dropna().rolling(4, min_periods=1).mean().reindex(s.index).ffill())
    df["last_active_level"] = level.groupby(df["series_id"], observed=True).shift(14)

    # G4 calendar (known in advance)
    df["dow"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    df["day_of_month"] = df["date"].dt.day

    # G5 promo + holiday (known in advance). Promotions are only recorded from the first
    # date any promo appears (2014-04-01 for Favorita); before that a 0 means "unknown".
    promo_start = df.loc[(df["split"] != "test") & (df["onpromotion"] > 0), "date"].min()
    df["onpromotion"] = df["onpromotion"].where(df["date"] >= promo_start)
    df["is_holiday"] = df["holiday"].notna().astype("int8")

    # G6 static labels as categories
    for c in ["store_nbr", "cluster"]:
        df[c] = df[c].astype(int).astype(str).astype("category")
    for c in ["family", "type", "city"]:
        df[c] = df[c].astype(str).astype("category")

    # G7 aggregates, 14 days back: whole store total, and this family's total across the city
    def group_lag(keys, name):
        tot = df.groupby(keys + ["date"], observed=True)["y_real"].sum(min_count=1).rename(name)
        tot = tot.groupby(level=list(range(len(keys))), observed=True).shift(14)
        return df.join(tot, on=keys + ["date"])
    df = group_lag(["store_nbr"], "store_lag_14")
    df = group_lag(["city", "family"], "cityfam_lag_14")

    cols = ["series_id", "date", "split", "valid"] + FEATURES_V1 + ["y"]
    return df[cols]


FEATURES_V0 = ["lag_14", "dow", "store_nbr", "family"]
FEATURES_V1 = (["lag_14", "lag_21", "lag_28", "lag_35", "lag_364",
                "roll_mean_14_28", "roll_std_14_28", "roll_mean_14_90",
                "days_since_last_sale", "last_active_level",
                "dow", "month", "day_of_month", "onpromotion", "is_holiday",
                "store_lag_14", "cityfam_lag_14",
                "store_nbr", "family", "type", "cluster", "city"])
ID_COLS = ["store_nbr", "family", "type", "cluster", "city"]       # labels, stored as 'category'


def model_input(df, features=FEATURES_V0, encoding="category"):
    """Return X in the form a model can read. Pick the encoding for your model:

    encoding="category"  XGBoost (enable_categorical=True) or HistGradientBoosting:
                         reads labels directly; missing values (NaN) handled natively.
    encoding="codes"     scikit-learn trees (DT, RF, AdaBoost, GB): one integer per label.
                         Compact, but the integers carry a fake order (store 10 < store 11).
    encoding="onehot"    scikit-learn trees: one 0/1 column per label. No fake order, many columns.
    For "codes" and "onehot", missing values are filled with -1 (sales are never negative,
    so trees can still tell "missing" apart).
    For v1 pass features=FEATURES_V1.
    """
    X = df[features].copy()
    ids = [c for c in ID_COLS if c in features]
    if encoding == "codes":
        for c in ids:
            X[c] = X[c].cat.codes
        X = X.fillna(-1)
    elif encoding == "onehot":
        X = pd.get_dummies(X, columns=ids, dtype="uint8").fillna(-1)
    elif encoding != "category":
        raise ValueError("encoding must be 'category', 'codes' or 'onehot'")
    return X


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "favorita"
    df = pd.read_parquet(paths.interim(name) / f"{name}_split.parquet")

    v0 = build_features_v0(df.copy())
    v0.to_parquet(paths.features(name) / f"{name}_features_v0.parquet", index=False)
    print("v0", v0.shape)

    v1 = build_features_v1(df.copy())
    out = paths.features(name) / f"{name}_features_v1.parquet"
    v1.to_parquet(out, index=False)
    print("v1", v1.shape, "->", out)
    print("missing share per feature (all rows):")
    print(v1[FEATURES_V1].isna().mean().round(3).to_string())
