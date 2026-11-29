"""Forecast explorer: inspect actuals, forecast, and stocking quantity for one series."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.charts import series_error_bars_chart, series_forecast_chart
from app.core.data import (
    load_features_test,
    load_k_table,
    load_model_yhat,
    load_policy_preds,
    load_series_meta,
    series_label_for_id,
)
from app.core.glossary import TOOLTIPS
from app.core.stocking import interpolate_k, parse_ratio, stocking_summary
from app.core.ui import check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]
ratio = st.session_state["cost_ratio"]

render_page_header(
    "Forecast explorer",
    "For this store and product, what did we forecast, what did we stock, and what really sold?",
    ds,
)

if not check_dataset_ready(ds):
    st.stop()

sid = st.session_state.get("series_id")
if not sid:
    st.warning("Select a store and product in the sidebar.")
    st.stop()

meta = load_series_meta(ds)
preds = load_policy_preds(ds)
feats = load_features_test(ds)
k_table = load_k_table(ds)

df = preds[preds["series_id"] == sid].sort_values("date").copy()
if df.empty:
    st.info("This series has no test rows.")
    st.stop()

# Merge known-in-advance overlays (promotion, holiday) if available
overlay_cols = [c for c in ["onpromotion", "is_holiday", "snap", "sell_price"] if c in feats.columns]
if overlay_cols:
    f_sub = feats[feats["series_id"] == sid][["date"] + overlay_cols]
    df = df.merge(f_sub, on="date", how="left")

c_u, c_o = parse_ratio(ratio)
k_val, _, _ = interpolate_k(k_table, c_u, c_o, model="xgb")
df["q"] = k_val * df["yhat"]
df["decision_date"] = df["date"] - pd.Timedelta(days=14)

series_title = series_label_for_id(meta, sid, ds)

# Controls above chart
ctrl_cols = st.columns([2, 1, 2]) if ds == "m5" else st.columns([2, 2])
with ctrl_cols[0]:
    view = st.segmented_control(
        "View",
        options=["Units", "Error", "Compare models"],
        default="Units",
        key="exp_view",
    )
    if not view:
        view = "Units"

cadence = "Daily"
if ds == "m5":
    with ctrl_cols[1]:
        cadence = st.segmented_control("Cadence", options=["Daily", "Weekly"], default="Daily", key="exp_cad") or "Daily"

compare_col = None
if view == "Compare models":
    yhat_df = load_model_yhat(ds)
    if yhat_df is not None:
        model_cols = [c for c in yhat_df.columns if c not in ("series_id", "date", "xgb")]
        with ctrl_cols[-1]:
            compare_col = st.selectbox("Overlay model", options=model_cols, index=0)
        if compare_col:
            m_sub = yhat_df[yhat_df["series_id"] == sid][["date", compare_col]]
            df = df.merge(m_sub, on="date", how="left")
    else:
        st.caption("Model comparison file (`model_test_yhat.parquet`) is not available.")

stats = stocking_summary(df["y"].to_numpy(), df["yhat"].to_numpy(), df["q"].to_numpy(), c_u, c_o)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Series WAPE", f"{stats['wape'] * 100:.1f}%", help=TOOLTIPS["wape"], border=True)
m2.metric("Units sold", f"{stats['total_y']:,.0f}", help="Total actual units sold in test window.", border=True)
m3.metric("Days short (y > q)", f"{stats['days_short']}", help="Days where demand exceeded stocked quantity q.", border=True)
m4.metric("Days with leftovers (q > y)", f"{stats['days_leftover']}", help="Days where stocked quantity q exceeded demand.", border=True)

plot_df = df.copy()
if cadence == "Weekly":
    agg = {"y": "sum", "yhat": "sum", "q": "sum"}
    if compare_col and compare_col in plot_df.columns:
        agg[compare_col] = "sum"
    plot_df = plot_df.set_index("date").resample("W-MON").agg(agg).reset_index()

if view == "Error":
    st.plotly_chart(
        series_error_bars_chart(plot_df, f"{series_title}: daily forecast error (y - yhat)"),
        use_container_width=True,
    )
else:
    st.plotly_chart(
        series_forecast_chart(
            plot_df,
            f"{series_title}: actual vs forecast & stock q (k = {k_val:.2f} at {ratio})",
            compare_col=compare_col if view == "Compare models" else None,
            compare_label=compare_col,
        ),
        use_container_width=True,
    )

with st.expander("Daily forecast and stocking table", expanded=False):
    show_cols = ["date", "decision_date", "y", "yhat", "q"]
    if compare_col and compare_col in df.columns:
        show_cols.append(compare_col)
    for extra in overlay_cols:
        if extra in df.columns:
            show_cols.append(extra)
    tbl = df[show_cols].copy()
    tbl["date"] = tbl["date"].dt.strftime("%Y-%m-%d")
    tbl["decision_date"] = tbl["decision_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    st.download_button(
        "Download series CSV",
        data=tbl.to_csv(index=False).encode("utf-8"),
        file_name=f"{ds}_{sid}_forecast.csv",
        mime="text/csv",
    )

render_how_to_read("explorer")
