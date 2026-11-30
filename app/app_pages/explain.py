"""Why this forecast (Analysis F): single-forecast waterfall and global feature importance."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.charts import importance_bar_chart, waterfall_chart
from app.core.data import (
    available_importances,
    format_date,
    load_importance,
    load_series_meta,
    series_features,
    series_label_for_id,
)
from app.core.glossary import FEATURE_GROUPS, feature_label
from app.core.model import explain_row, load_xgb_bundle
from app.core.ui import bordered_metric, check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]

render_page_header(
    "Why this forecast",
    "Which inputs drive the model, overall and for this single forecast?",
    ds,
)

if not check_dataset_ready(ds):
    st.stop()

view = st.radio(
    "View",
    options=["This forecast", "Whole model"],
    horizontal=True,
    key="explain_view",
)

if view == "This forecast":
    sid = st.session_state.get("series_id")
    if not sid:
        st.warning("Select a store and product in the sidebar.")
        st.stop()

    meta = load_series_meta(ds)
    bundle = load_xgb_bundle(ds)
    series_feats = series_features(ds, sid)  # cached small copy of this series' rows, sorted by date

    if series_feats.empty or bundle is None:
        st.info("Feature rows or live model not available for this series.")
        st.stop()

    dates = list(series_feats["date"])
    sel_date = st.selectbox(
        "Target day (t)",
        options=dates,
        index=len(dates) // 2,
        format_func=format_date,
    )
    row = series_feats[series_feats["date"] == sel_date].iloc[[0]]

    with st.spinner("Computing exact tree contributions..."):
        base_val, contribs, raw_pred, clipped_pred = explain_row(bundle, row)

    pos = contribs[contribs > 0].sort_values(ascending=False)
    neg = contribs[contribs < 0].sort_values(ascending=True)

    c1, c2, c3, c4 = st.columns(4)
    bordered_metric(c1, "Baseline (average)", f"{base_val:,.1f}")
    bordered_metric(c2, "Final forecast (yhat)", f"{clipped_pred:,.1f}")
    if not pos.empty:
        bordered_metric(c3, "Top upward driver", feature_label(pos.index[0]), delta=f"{pos.iloc[0]:+,.1f}", delta_color="off", help=f"Model input: {pos.index[0]}")
    else:
        bordered_metric(c3, "Top upward driver", "None")
    if not neg.empty:
        bordered_metric(c4, "Top downward driver", feature_label(neg.index[0]), delta=f"{neg.iloc[0]:+,.1f}", delta_color="off", help=f"Model input: {neg.index[0]}")
    else:
        bordered_metric(c4, "Top downward driver", "None")

    # Auto-written summary sentence
    top_abs = contribs.reindex(contribs.abs().sort_values(ascending=False).index)
    top_two = list(top_abs.index[:2])
    top_groups = {FEATURE_GROUPS.get(f, "other").lower() for f in top_two}
    promo_note = ""
    if "onpromotion" in contribs.index and abs(contribs["onpromotion"]) >= 1.0:
        promo_note = f"; items on promotion add {contribs['onpromotion']:+,.1f} units"
    st.info(
        f"Most of this forecast comes from **{' and '.join(sorted(top_groups))}** "
        f"({' and '.join(feature_label(f).lower() if i else feature_label(f) for i, f in enumerate(top_two))}){promo_note}."
    )
    st.caption(
        "Model input names: " + ", ".join(f"{feature_label(f)} = `{f}`" for f in top_two)
        + ". Hover a bar to see the input name; sales inputs stop 14 days before the forecast day (t - 14)."
    )

    st.plotly_chart(
        waterfall_chart(
            base_val,
            contribs,
            clipped_pred,
            f"{series_label_for_id(meta, sid, ds)} on {format_date(sel_date)}: feature contributions",
        ),
        width="stretch", theme=None)

else:
    models = available_importances(ds)
    if not models:
        st.info("No feature importance files found for this dataset.")
        st.stop()
    default_idx = models.index("xgb") if "xgb" in models else 0
    sel_model = st.selectbox("Model", options=models, index=default_idx)
    imp_df = load_importance(ds, sel_model)
    if imp_df is None or imp_df.empty:
        st.info(f"No importance data for `{sel_model}`.")
        st.stop()

    st.plotly_chart(
        importance_bar_chart(imp_df, f"{sel_model}: feature importance by feature group"),
        width="stretch", theme=None)

render_how_to_read("explain")
