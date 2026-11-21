"""Build the feature table from the split table.

v0 = the smallest useful table so Team B can start training:
     lag_14 (sales 14 days earlier), dow (day of week), store_nbr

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

    # 3. dow: day of week, 0 = Monday ... 6 = Sunday (known in advance)
    df["dow"] = df["date"].dt.day_of_week
    
    # 4. Drop the first 14 days of each series (no lag_14 available)
    df = df.dropna(subset=["lag_14"])

    # 5. Keep only what Team B needs, in the shared-contract order
    cols = ["series_id", "date", "split", "valid", "lag_14", "dow", "store_nbr", "y"]
    return df[cols]


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "favorita"
    df = pd.read_parquet(f"data/interim/{name}_split.parquet")
    feats = build_features_v0(df)

    out = f"data/features/{name}_features_v0.parquet"
    feats.to_parquet(out, index=False)
    print(feats.shape, "->", out)
    print(feats.head())