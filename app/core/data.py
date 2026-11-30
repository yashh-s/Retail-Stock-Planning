"""Cached data loaders and dataset metadata for the Stock Planner app."""
from __future__ import annotations

import json
from pathlib import Path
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


@st.cache_data(show_spinner=False)
def load_policy_preds(ds: str) -> pd.DataFrame:
    p = dataset_dir(ds) / "policy_test_preds.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["series_id"] = df["series_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def load_features_test(ds: str) -> pd.DataFrame:
    p = dataset_dir(ds) / "features_test.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["series_id"] = df["series_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def load_model_yhat(ds: str) -> pd.DataFrame | None:
    p = dataset_dir(ds) / "model_test_yhat.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df["series_id"] = df["series_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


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
    if meta.empty:
        return None
    if ds == "favorita":
        pref = meta[(meta["store_nbr"] == "44") & (meta["family"] == "GROCERY I")]
        if not pref.empty:
            return str(pref.iloc[0]["series_id"])
        groc = meta[meta["family"] == "GROCERY I"]
        if not groc.empty:
            return str(groc.iloc[0]["series_id"])
    return str(meta.iloc[0]["series_id"])
