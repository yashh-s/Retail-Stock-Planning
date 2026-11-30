"""Cached data loaders and dataset metadata for the Stock Planner app."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from pipeline import paths

FINAL_MODELS_DIR = paths.ROOT / "final_models"

DATASET_LABELS = {
    "favorita": "Favorita",
    "m5": "Walmart",
}


def dataset_dir(ds: str) -> Path:
    return FINAL_MODELS_DIR / ds


def dataset_available(ds: str) -> bool:
    d = dataset_dir(ds)
    return (d / "policy_test_preds.parquet").exists() and (d / "xgb.joblib").exists()


def dataset_badge(ds: str) -> str:
    return DATASET_LABELS.get(ds, ds)


def format_date(val) -> str:
    ts = pd.Timestamp(val)
    return ts.strftime("%a %d %b %Y").replace(" 0", " ")


@st.cache_data(show_spinner=False)
def load_split_summary(ds: str) -> dict | None:
    p = dataset_dir(ds) / "split_summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_manifest(ds: str) -> dict | None:
    p = dataset_dir(ds) / "manifest.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_series_meta(ds: str) -> pd.DataFrame:
    p = dataset_dir(ds) / "series_meta.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, dtype=str)


# Large frames are cached with st.cache_resource: every caller gets the SAME object (st.cache_data would
# pickle a full copy on every call). Callers must treat them as read-only and copy only small slices.


@st.cache_resource(show_spinner="Loading test predictions...")
def load_policy_preds(ds: str) -> pd.DataFrame:
    p = dataset_dir(ds) / "policy_test_preds.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["series_id"] = df["series_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_resource(show_spinner="Loading test features...")
def load_features_test(ds: str) -> pd.DataFrame:
    p = dataset_dir(ds) / "features_test.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["series_id"] = df["series_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_resource(show_spinner="Loading model forecasts...")
def load_model_yhat(ds: str) -> pd.DataFrame | None:
    p = dataset_dir(ds) / "model_test_yhat.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df["series_id"] = df["series_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_resource(show_spinner=False)
def _row_index(ds: str, which: str) -> dict:
    """series_id -> integer row positions in policy_test_preds ("preds") or features_test ("feats")."""
    df = load_policy_preds(ds) if which == "preds" else load_features_test(ds)
    if df.empty:
        return {}
    return df.groupby("series_id", observed=True, sort=False).indices


@st.cache_data(show_spinner=False, max_entries=64)
def series_preds(ds: str, series_id: str) -> pd.DataFrame:
    """policy_test_preds rows of one series, sorted by date (a small copy)."""
    pos = _row_index(ds, "preds").get(str(series_id))
    if pos is None:
        return load_policy_preds(ds).iloc[0:0].copy()
    return load_policy_preds(ds).iloc[pos].sort_values("date").reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=64)
def series_features(ds: str, series_id: str) -> pd.DataFrame:
    """features_test rows of one series, sorted by date (a small copy)."""
    pos = _row_index(ds, "feats").get(str(series_id))
    if pos is None:
        return load_features_test(ds).iloc[0:0].copy()
    return load_features_test(ds).iloc[pos].sort_values("date").reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def headline_preds(ds: str) -> pd.DataFrame:
    """in_baseline rows of policy_test_preds sorted by (series_id, date). Shared object: read-only."""
    preds = load_policy_preds(ds)
    if "in_baseline" in preds.columns and preds["in_baseline"].any():
        preds = preds[preds["in_baseline"]]
    return preds.sort_values(["series_id", "date"], kind="stable").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def model_yhat_columns(ds: str) -> list[str]:
    """Float forecast columns of model_test_yhat.parquet, read from the schema only (no data loaded)."""
    import pyarrow.parquet as pq
    import pyarrow.types as pat

    p = dataset_dir(ds) / "model_test_yhat.parquet"
    if not p.exists():
        return []
    schema = pq.read_schema(p)
    return [
        f.name
        for f in schema
        if f.name not in ("series_id", "date", "in_baseline") and pat.is_floating(f.type)
    ]


@st.cache_data(show_spinner=False, max_entries=128)
def series_model_yhat(ds: str, series_id: str, model: str) -> pd.DataFrame | None:
    """date + one model's forecast for one series, read with a column projection and a row filter."""
    p = dataset_dir(ds) / "model_test_yhat.parquet"
    if not p.exists() or model not in model_yhat_columns(ds):
        return None
    cols = ["series_id", "date", model]
    try:
        df = pd.read_parquet(p, columns=cols, filters=[("series_id", "==", str(series_id))])
    except Exception:  # filter not supported on this column type: read the 3 columns, filter in pandas
        df = pd.read_parquet(p, columns=cols)
    df = df[df["series_id"].astype(str) == str(series_id)]
    out = df[["date", model]].copy()
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values("date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_test_scores(ds: str) -> pd.DataFrame:
    p = dataset_dir(ds) / "test_scores.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_k_table(ds: str) -> pd.DataFrame:
    p = dataset_dir(ds) / "k_table.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_k_curves(ds: str) -> pd.DataFrame | None:
    p = dataset_dir(ds) / "k_curves.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_results(ds: str) -> pd.DataFrame | None:
    p = dataset_dir(ds) / "results.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_ablation(ds: str) -> pd.DataFrame | None:
    p = dataset_dir(ds) / "ablation.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def available_importances(ds: str) -> list[str]:
    imp_dir = dataset_dir(ds) / "importance"
    if not imp_dir.is_dir():
        return []
    return sorted(p.stem for p in imp_dir.glob("*.csv"))


@st.cache_data(show_spinner=False)
def load_importance(ds: str, model: str) -> pd.DataFrame | None:
    p = dataset_dir(ds) / "importance" / f"{model}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def headline_series_ids(ds: str) -> list[str]:
    """Series with at least one in_baseline row in policy_test_preds: the series the headline scores cover."""
    preds = load_policy_preds(ds)
    if preds.empty:
        return []
    if "in_baseline" in preds.columns:
        preds = preds[preds["in_baseline"]]
    return sorted(preds["series_id"].unique().tolist())


@st.cache_data(show_spinner=False)
def series_total_y(ds: str) -> pd.Series:
    """Total test-window sales per headline series (index = series_id), summed over in_baseline rows."""
    preds = load_policy_preds(ds)
    if preds.empty:
        return pd.Series(dtype=float)
    if "in_baseline" in preds.columns:
        preds = preds[preds["in_baseline"]]
    return preds.groupby("series_id", observed=True)["y"].sum().astype(float)


@st.cache_data(show_spinner=False)
def load_eval_series_meta(ds: str) -> pd.DataFrame:
    """series_meta restricted to headline series (at least one in_baseline row): what the pickers and Random offer."""
    meta = load_series_meta(ds)
    if meta.empty:
        return meta
    have = set(headline_series_ids(ds))
    return meta[meta["series_id"].isin(have)].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def daily_totals(ds: str) -> pd.DataFrame:
    """Total y and yhat per date over all policy_test_preds rows."""
    preds = load_policy_preds(ds)
    return preds.groupby("date", as_index=False)[["y", "yhat"]].sum().sort_values("date")


@st.cache_data(show_spinner=False)
def all_series_summary(ds: str, c_u: float, c_o: float, k: float, q_col: str | None = None) -> dict:
    """Stocking summary on all in_baseline rows (the planner's All series scope): q = yhat ("naive"),
    q = k * yhat ("k") and, if q_col is given, the saved policy column, e.g. q_9to1 ("saved")."""
    from app.core.stocking import stocking_summary

    head = headline_preds(ds)
    y = head["y"].to_numpy(dtype=float)
    yhat = head["yhat"].to_numpy(dtype=float)
    out = {
        "naive": stocking_summary(y, yhat, yhat, c_u, c_o),
        "k": stocking_summary(y, yhat, k * yhat, c_u, c_o),
        "n_series": len(headline_series_ids(ds)),
    }
    if q_col and q_col in head.columns:
        out["saved"] = stocking_summary(y, yhat, head[q_col].to_numpy(dtype=float), c_u, c_o)
    return out


@st.cache_data(show_spinner=False, max_entries=16)
def rows_for_series(ds: str, series_ids: tuple[str, ...]) -> pd.DataFrame:
    """policy_test_preds rows of several series (e.g. one store), via the row index; a copy."""
    idx = _row_index(ds, "preds")
    pos = [idx[s] for s in series_ids if s in idx]
    preds = load_policy_preds(ds)
    if not pos:
        return preds.iloc[0:0].copy()
    return preds.iloc[np.sort(np.concatenate(pos))].reset_index(drop=True)


def series_label_for_id(meta: pd.DataFrame, series_id: str, ds: str) -> str:
    if meta.empty:
        return series_id
    row = meta[meta["series_id"] == str(series_id)]
    if row.empty:
        return series_id
    r = row.iloc[0]
    if ds == "favorita":
        return f"Store {r['store_nbr']} · {r['family']}"
    return f"{r['store_id']} · {r['item_id']}"


def get_default_series(meta: pd.DataFrame, ds: str) -> str | None:
    """Favorita: store 44 GROCERY I. M5: the series with the largest total y in policy_test_preds."""
    if meta.empty:
        return None
    if ds == "favorita":
        pref = meta[(meta["store_nbr"] == "44") & (meta["family"] == "GROCERY I")]
        if not pref.empty:
            return str(pref.iloc[0]["series_id"])
        groc = meta[meta["family"] == "GROCERY I"]
        if not groc.empty:
            return str(groc.iloc[0]["series_id"])
    else:
        tot = series_total_y(ds)
        tot = tot[tot.index.astype(str).isin(set(meta["series_id"]))]
        if not tot.empty:
            return str(tot.idxmax())
    return str(meta.iloc[0]["series_id"])


VOLUME_TIERS = ["Low", "Medium-Low", "Medium-High", "High"]


@st.cache_resource(show_spinner="Preparing error analysis...")
def load_error_frame(ds: str) -> pd.DataFrame:
    """policy_test_preds merged with series_meta and the features the Errors page breaks down by.

    Cached once per dataset. Rows are all valid test rows; `in_baseline` marks the headline rows that
    test_scores.csv is computed on. `volume_tier` is the quartile of each series' mean y on the headline rows
    (ranked with method="first", so ties never produce duplicate bin edges).
    """
    preds = load_policy_preds(ds)
    if preds.empty:
        return preds
    meta = load_series_meta(ds)
    df = preds.merge(meta, on="series_id", how="left")

    feats = load_features_test(ds)
    keep = [
        c
        for c in ["dow", "is_holiday", "onpromotion", "snap", "event_Cultural", "event_National",
                  "event_Religious", "event_Sporting"]
        if c in feats.columns
    ]
    if keep:
        df = df.merge(feats[["series_id", "date"] + keep], on=["series_id", "date"], how="left")

    df["abs_err"] = (df["y"] - df["yhat"]).abs()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    if "dow" in df.columns:
        df["dow"] = df["dow"].astype("Int64").map(
            {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
        )
    if "is_holiday" in df.columns:
        df["holiday_flag"] = np.where(df["is_holiday"].fillna(0) > 0, "Holiday", "No holiday")
    if "onpromotion" in df.columns:
        df["onpromotion_flag"] = np.where(df["onpromotion"].fillna(0) > 0, "Promo (>0)", "No promo (0)")
    if "snap" in df.columns:
        df["snap_flag"] = np.where(df["snap"].fillna(0) > 0, "SNAP day", "No SNAP day")
    event_cols = [c for c in df.columns if c.startswith("event_")]
    if event_cols:
        df["event_flag"] = np.where((df[event_cols].fillna(0) > 0).any(axis=1), "Event day", "No event")
    df["restart_rows"] = np.where(df["in_baseline"], "In baseline", "Restart row (not in baseline)")

    head = df[df["in_baseline"]]
    mean_y = head.groupby("series_id", observed=True)["y"].mean()
    tiers = pd.qcut(mean_y.rank(method="first"), q=4, labels=VOLUME_TIERS)
    df["volume_tier"] = df["series_id"].map(tiers.astype(str))
    df.loc[df["volume_tier"] == "nan", "volume_tier"] = np.nan

    for c in df.columns:  # keep the cached frame small
        if df[c].dtype == object or str(df[c].dtype) in ("str", "string"):
            df[c] = df[c].astype("category")
    return df


@st.cache_resource(show_spinner=False)
def load_error_frame_headline(ds: str) -> pd.DataFrame:
    """The in_baseline rows of load_error_frame (shared object: read-only)."""
    df = load_error_frame(ds)
    if df.empty:
        return df
    return df[df["in_baseline"]].reset_index(drop=True)
