"""Forecast explorer: inspect actuals, forecast, and stocking quantity for one series."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.charts import series_error_bars_chart, series_forecast_chart
from app.core.data import (
    load_k_table,
    load_series_meta,
    model_yhat_columns,
    series_features,
    series_label_for_id,
    series_model_yhat,
    series_preds,
)
from app.core.glossary import TOOLTIPS
from app.core.stocking import interpolate_k, parse_ratio, stocking_summary
from app.core.ui import bordered_metric, check_dataset_ready, render_how_to_read, render_page_header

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
k_table = load_k_table(ds)

df = series_preds(ds, sid)  # cached small copy of this series' rows, sorted by date
f_series = series_features(ds, sid)
if df.empty:
    st.info("This series has no test rows.")
    st.stop()

# Merge known-in-advance overlays (promotion, holiday) if available
event_cols = [c for c in f_series.columns if c.startswith("event_")]
overlay_cols = [c for c in ["onpromotion", "is_holiday", "snap", "sell_price"] if c in f_series.columns] + event_cols
if overlay_cols:
    df = df.merge(f_series[["date"] + overlay_cols], on="date", how="left")
if event_cols:
    # M5 has no holiday column: an event day is any day with an event_* flag set
    df["event_day"] = (df[event_cols].fillna(0) == 1).any(axis=1).astype(int)
    overlay_cols.append("event_day")

c_u, c_o = parse_ratio(ratio)
k_val, _, _ = interpolate_k(k_table, c_u, c_o, model="xgb")
df["q"] = k_val * df["yhat"]
df["decision_date"] = df["date"] - pd.Timedelta(14, unit="D")

series_title = series_label_for_id(meta, sid, ds)

# Controls above chart
ctrl_cols = st.columns([2, 1, 2]) if ds == "m5" else st.columns([2, 2])
with ctrl_cols[0]:
    view = st.radio(
        "View",
        options=["Units", "Error", "Compare models"],
        horizontal=True,
        key="exp_view",
    )

cadence = "Daily"
if ds == "m5":
    with ctrl_cols[1]:
        cadence = st.radio("Cadence", options=["Daily", "Weekly"], horizontal=True, key="exp_cad")

compare_col = None
if view == "Compare models":
    # only the float forecast columns (from the parquet schema): not the keys, not in_baseline, not xgb itself
    model_cols = [c for c in model_yhat_columns(ds) if c != "xgb"]
    if model_cols:
        with ctrl_cols[-1]:
            compare_col = st.selectbox("Overlay model", options=model_cols, index=0)
        if compare_col:
            # reads only this model's column for this series (cached by dataset, series, model)
            m_sub = series_model_yhat(ds, sid, compare_col)
            if m_sub is not None:
                df = df.merge(m_sub, on="date", how="left")
    else:
        st.caption("Model comparison file (`model_test_yhat.parquet`) is not available.")

stats = stocking_summary(df["y"].to_numpy(), df["yhat"].to_numpy(), df["q"].to_numpy(), c_u, c_o)

m1, m2, m3, m4 = st.columns(4)
bordered_metric(m1, "Series WAPE", f"{stats['wape'] * 100:.1f}%", help=TOOLTIPS["wape"])
bordered_metric(m2, "Units sold", f"{stats['total_y']:,.0f}", help="Total actual units sold in test window.")
bordered_metric(m3, "Days short (y > q)", f"{stats['days_short']}", help="Days where demand exceeded stocked quantity q.")
bordered_metric(m4, "Days with leftovers (q > y)", f"{stats['days_leftover']}", help="Days where stocked quantity q exceeded demand.")

plot_df = df.copy()
if cadence == "Weekly":
    agg = {"y": "sum", "yhat": "sum", "q": "sum"}
    if compare_col and compare_col in plot_df.columns:
        agg[compare_col] = "sum"
    for flag in ("snap", "event_day", "is_holiday", "onpromotion"):  # keep the overlays: max over the week
        if flag in plot_df.columns:
            agg[flag] = "max"
    plot_df = plot_df.set_index("date").resample("W-SUN").agg(agg).reset_index()

if view == "Error":
    st.plotly_chart(
        series_error_bars_chart(plot_df, f"{series_title}: daily forecast error (y - yhat)"),
        width="stretch", theme=None)
else:
    st.plotly_chart(
        series_forecast_chart(
            plot_df,
            f"{series_title}: actual vs forecast & stock q (k = {k_val:.2f} at {ratio})",
            compare_col=compare_col if view == "Compare models" else None,
            compare_label=compare_col,
            bin_days=7 if cadence == "Weekly" else 1,
        ),
        width="stretch", theme=None)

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
    st.dataframe(tbl, width="stretch", hide_index=True)
    st.download_button(
        "Download series CSV",
        data=tbl.to_csv(index=False).encode("utf-8"),
        file_name=f"{ds}_{sid}_forecast.csv",
        mime="text/csv",
    )

render_how_to_read("explorer")
