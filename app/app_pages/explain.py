"""Why this forecast (Analysis F): single-forecast waterfall and global feature importance."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.charts import importance_bar_chart, waterfall_chart
from app.core.data import (
    available_importances,
    format_date,
    load_features_test,
    load_importance,
    load_series_meta,
    series_label_for_id,
)
from app.core.glossary import FEATURE_GROUPS
from app.core.model import explain_row, load_xgb_bundle
from app.core.ui import check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]

render_page_header(
    "Why this forecast",
    "Which inputs drive the model, overall and for this single forecast?",
    ds,
)

if not check_dataset_ready(ds):
    st.stop()

view = st.segmented_control(
    "View",
    options=["This forecast", "Whole model"],
    default="This forecast",
    key="explain_view",
) or "This forecast"

if view == "This forecast":
    sid = st.session_state.get("series_id")
    if not sid:
        st.warning("Select a store and product in the sidebar.")
        st.stop()

    feats = load_features_test(ds)
    meta = load_series_meta(ds)
    bundle = load_xgb_bundle(ds)
    series_feats = feats[feats["series_id"] == sid].sort_values("date")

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
    c1.metric("Baseline (average)", f"{base_val:,.1f}", border=True)
    c2.metric("Final forecast (yhat)", f"{clipped_pred:,.1f}", border=True)
    if not pos.empty:
        c3.metric("Top upward driver", pos.index[0], delta=f"{pos.iloc[0]:+,.1f}", delta_color="off", border=True)
    else:
        c3.metric("Top upward driver", "None", border=True)
    if not neg.empty:
        c4.metric("Top downward driver", neg.index[0], delta=f"{neg.iloc[0]:+,.1f}", delta_color="off", border=True)
    else:
        c4.metric("Top downward driver", "None", border=True)

    # Auto-written summary sentence
    top_abs = contribs.reindex(contribs.abs().sort_values(ascending=False).index)
    top_two = list(top_abs.index[:2])
    top_groups = {FEATURE_GROUPS.get(f, "other").lower() for f in top_two}
    promo_note = ""
    if "onpromotion" in contribs.index and abs(contribs["onpromotion"]) >= 1.0:
        promo_note = f"; `onpromotion` adds {contribs['onpromotion']:+,.1f} units"
    st.info(
        f"Most of this forecast comes from **{' and '.join(sorted(top_groups))}** "
        f"(`{'`, `'.join(top_two)}`){promo_note}."
    )

    st.plotly_chart(
        waterfall_chart(
            base_val,
            contribs,
            clipped_pred,
            f"{series_label_for_id(meta, sid, ds)} on {format_date(sel_date)}: feature contributions",
        ),
        use_container_width=True,
    )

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
        use_container_width=True,
    )

render_how_to_read("explain")
