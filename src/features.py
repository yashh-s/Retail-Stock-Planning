"""Build the feature table from the split table.

v0 = the smallest useful table so Team B can start training:
     lag_14 (sales 14 days earlier), dow (day of week), store_nbr, family
     store_nbr and family are labels, stored as pandas 'category' (see note at the bottom)

Run from the repo root:   python src/features.py
Input:   data/interim/favorita_split.parquet
Output:  data/features/favorita_features_v0.parquet
"""
import sys
import pandas as pd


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


FEATURES_V0 = ["lag_14", "dow", "store_nbr", "family"]   # model inputs X (y is the target)
ID_COLS = ["store_nbr", "family"]                          # labels, stored as 'category'


def model_input(df, features=FEATURES_V0, encoding="category"):
    """Return X in the form a model can read. Pick the encoding for your model:

    encoding="category"  XGBoost (enable_categorical=True) or HistGradientBoosting:
                         the model reads the labels directly. 4 columns.
    encoding="codes"     scikit-learn trees (DT, RF, AdaBoost, GB): one integer per label.
                         Compact, but the integers carry a fake order (store 10 < store 11).
    encoding="onehot"    scikit-learn trees: one 0/1 column per label (store_10, family_BEVERAGES, ...).
                         No fake order, but 2 + 51 + 32 = 85 columns, so more memory and slower fits.
    """
    X = df[features].copy()
    ids = [c for c in ID_COLS if c in features]
    if encoding == "codes":
        for c in ids:
            X[c] = X[c].cat.codes
    elif encoding == "onehot":
        X = pd.get_dummies(X, columns=ids, dtype="uint8")
    elif encoding != "category":
        raise ValueError("encoding must be 'category', 'codes' or 'onehot'")
    return X


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "favorita"
    df = pd.read_parquet(f"data/interim/{name}_split.parquet")
    feats = build_features_v0(df)

    out = f"data/features/{name}_features_v0.parquet"
    feats.to_parquet(out, index=False)
    print(feats.shape, "->", out)
    print(feats.head())
