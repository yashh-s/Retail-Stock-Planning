"""Live XGBoost loading, category alignment, prediction, and tree contributions."""
from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from app.core.data import dataset_dir
from pipeline.data_prep import features as F


@st.cache_resource(show_spinner=False)
def load_xgb_bundle(ds: str) -> dict | None:
    p = dataset_dir(ds) / "xgb.joblib"
    if not p.exists():
        return None
    with warnings.catch_warnings():
        # XGBoost warns when a pickled model is loaded by another XGBoost build; the predictions are checked
        # against the saved yhat by app/tests/check_numbers.py.
        warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
        warnings.filterwarnings("ignore", message=".*serialized model.*")
        return joblib.load(p)


def align_categories(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Ensure categorical columns match the exact training category levels and order."""
    out = df.copy()
    for col, levels in bundle.get("cat_levels", {}).items():
        if col in out.columns:
            out[col] = pd.Categorical(out[col].astype(str), categories=list(levels))
    return out


def prepare_matrix(bundle: dict, rows_df: pd.DataFrame) -> pd.DataFrame:
    aligned = align_categories(rows_df, bundle)
    Xe = F.model_input(aligned, features=bundle["features"], encoding=bundle["encoding"])
    expected = list(bundle["columns"])
    if list(Xe.columns) != expected:
        raise ValueError(f"Encoded columns {list(Xe.columns)} != expected {expected}")
    return Xe


def predict_xgb(bundle: dict, rows_df: pd.DataFrame) -> np.ndarray:
    """Predict exactly as pipeline.benchmark.final_test.predict does."""
    Xe = prepare_matrix(bundle, rows_df)
    est = bundle["estimator"]
    kw = {}
    if hasattr(est, "get_booster") and bundle.get("best_iter"):
        kw["iteration_range"] = (0, int(bundle["best_iter"]))
    return np.clip(est.predict(Xe, **kw), 0.0, None)


def explain_row(bundle: dict, row_df: pd.DataFrame) -> tuple[float, pd.Series, float, float]:
    """Return (base_value, feature_contributions, raw_pred, clipped_pred) for a single row."""
    single = row_df.iloc[[0]]
    Xe = prepare_matrix(bundle, single)
    est = bundle["estimator"]
    booster = est.get_booster()
    dm = xgb.DMatrix(Xe, enable_categorical=True)
    kw = {}
    if bundle.get("best_iter"):
        kw["iteration_range"] = (0, int(bundle["best_iter"]))
    contribs = booster.predict(dm, pred_contribs=True, **kw)[0]
    feat_names = list(Xe.columns)
    base_value = float(contribs[-1])
    feat_contribs = pd.Series(contribs[:-1], index=feat_names, dtype=float)
    raw_pred = float(base_value + feat_contribs.sum())
    clipped_pred = max(0.0, raw_pred)
    return base_value, feat_contribs, raw_pred, clipped_pred
