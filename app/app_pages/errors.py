"""Where it goes wrong (Analysis E): error breakdowns, bias, heatmap, and worst series."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.core.charts import _apply_layout, group_bias_chart, group_wape_chart
from app.core.data import load_error_frame, load_error_frame_headline, load_series_meta, series_label_for_id
from app.core.glossary import TOOLTIPS
from app.core.ui import bordered_metric, check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]

render_page_header(
    "Where it goes wrong",
    "For which stores, product groups, and days is the forecast worst, and does it over- or under-forecast?",
    ds,
    ignores_series=True,
)

if not check_dataset_ready(ds):
    st.stop()

meta = load_series_meta(ds)
# Shared cached objects (st.cache_resource): read-only here, never mutated
df_all = load_error_frame(ds)  # all valid test rows
df = load_error_frame_headline(ds)  # headline rows (in_baseline): the rows test_scores.csv is computed on

# Headline numbers use the in_baseline rows so they match test_scores.csv
overall_y = float(df["y"].sum())
overall_wape = float(df["abs_err"].sum() / overall_y) if overall_y > 0 else 0.0
overall_bias = float(df["yhat"].sum() / overall_y) if overall_y > 0 else 1.0

if ds == "favorita":
    breakdowns = {  # plainest first
        "Product family": "family",
        "Store": "store_nbr",
        "Month": "month",
        "Day of week": "dow",
        "Holiday": "holiday_flag",
        "Promotion": "onpromotion_flag",
        "City": "city",
        "Store type": "type",
        "Cluster": "cluster",
        "Volume tier": "volume_tier",
        "Restart rows": "restart_rows",
    }
else:
    breakdowns = {
        "Category": "cat_id",
        "Department": "dept_id",
        "Store": "store_id",
        "State": "state_id",
        "Month": "month",
        "Day of week": "dow",
        "SNAP day": "snap_flag",
        "Event day": "event_flag",
        "Volume tier": "volume_tier",
        "Restart rows": "restart_rows",
    }

BREAKDOWN_HELP = {
    "Product family": "Favorita's product groups (32 in this data), such as GROCERY I or PRODUCE.",
    "Category": "Walmart's three product categories: FOODS, HOBBIES and HOUSEHOLD.",
    "Department": "Walmart departments inside each category (for example FOODS_3).",
    "Store": "One bar per store.",
    "State": "The US state of the store (CA, TX or WI).",
    "City": "The city where the store is.",
    "Store type": "Favorita's own store type label (A to E), taken from its store list.",
    "Cluster": "Favorita's grouping of similar stores (17 clusters), taken from its store list.",
    "Month": "Calendar month of the forecast day.",
    "Day of week": "Weekday of the forecast day.",
    "Holiday": "Forecast days marked as a holiday in Favorita's holiday calendar versus other days.",
    "Promotion": "Forecast days with at least one item of the family on promotion versus none.",
    "SNAP day": "Days when food-stamp (SNAP) benefits are paid in the store's state versus other days.",
    "Event day": "Days with a sporting, cultural, national or religious event versus other days.",
    "Volume tier": "Series split into four equal groups by their average daily sales, from Low to High.",
    "Restart rows": "Days of series that restarted after a gap, so there were no sales 14 days earlier; "
    "these days are not in the headline WAPE.",
}

n_restart = int((~df_all["in_baseline"]).sum())
avail_breakdowns = {k: v for k, v in breakdowns.items() if v in df_all.columns}
if n_restart == 0:  # nothing to compare (every valid row is a headline row)
    avail_breakdowns.pop("Restart rows", None)

sel_label = st.radio(
    "Break down error by",
    options=list(avail_breakdowns.keys()),
    horizontal=True,
    key=f"err_breakdown_{ds}",
)
group_col = avail_breakdowns[sel_label]
if sel_label in BREAKDOWN_HELP:
    st.caption(BREAKDOWN_HELP[sel_label])

# Every breakdown uses the headline rows, except "Restart rows", which compares them with the rest
base = df_all if group_col == "restart_rows" else df
if group_col == "restart_rows":
    st.caption(f"{n_restart:,} restart rows in the test window.")

grp = (
    base.groupby(group_col, observed=True, as_index=False)
    .agg(y=("y", "sum"), yhat=("yhat", "sum"), abs_err=("abs_err", "sum"), rows=("y", "count"))
)
grp = grp[grp["y"] > 0].copy()
grp["WAPE"] = grp["abs_err"] / grp["y"]
grp["bias"] = grp["yhat"] / grp["y"]
grp = grp.rename(columns={group_col: "group"})
grp["group"] = grp["group"].astype(str)

worst_g = grp.sort_values("WAPE", ascending=False).iloc[0]
best_g = grp.sort_values("WAPE", ascending=True).iloc[0]

k1, k2, k3, k4 = st.columns(4)
bordered_metric(k1, "Overall test WAPE", f"{overall_wape * 100:.1f}%", help=TOOLTIPS["wape"])
bordered_metric(k2, "Overall bias (yhat / y)", f"{overall_bias:.2f}", help=TOOLTIPS["bias"])
bordered_metric(k3, "Highest-error group", str(worst_g["group"]), delta=f"WAPE {worst_g['WAPE']*100:.1f}%", delta_color="off")
bordered_metric(k4, "Lowest-error group", str(best_g["group"]), delta=f"WAPE {best_g['WAPE']*100:.1f}%", delta_color="off")

if ds == "favorita" and group_col == "month" and "2017-04" in set(grp["group"]):
    apr = grp[grp["group"] == "2017-04"].iloc[0]
    st.warning(
        f"**April 2017 effect:** WAPE rises to **{apr['WAPE']*100:.1f}%** (bias **{apr['bias']:.2f}**) "
        "because `lag_364` points back to the April 2016 earthquake demand spike."
    )

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        group_wape_chart(grp, overall_wape, f"Test WAPE by {sel_label.lower()}"),
        width="stretch", theme=None)
with c2:
    st.plotly_chart(
        group_bias_chart(grp, f"Forecast bias by {sel_label.lower()}"),
        width="stretch", theme=None)

# Store x Family (or Store x Dept) heatmap; a click on a cell opens that cell in the Explorer
row_dim = "store_nbr" if ds == "favorita" else "store_id"
col_dim = "family" if ds == "favorita" else "dept_id"
if row_dim in df.columns and col_dim in df.columns:
    with st.expander(f"Advanced: store x {'family' if ds == 'favorita' else 'department'} heatmap", expanded=False):
        hm = (
            df.groupby([row_dim, col_dim], observed=True, as_index=False)
            .agg(y=("y", "sum"), abs_err=("abs_err", "sum"))
        )
        hm[row_dim] = hm[row_dim].astype(str)
        hm[col_dim] = hm[col_dim].astype(str)
        hm["WAPE"] = np.where(hm["y"] > 0, hm["abs_err"] / hm["y"] * 100.0, np.nan)
        row_cats = sorted(hm[row_dim].unique(), key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
        col_cats = sorted(hm[col_dim].unique())
        piv = hm.pivot(index=row_dim, columns=col_dim, values="WAPE").reindex(index=row_cats, columns=col_cats)

        # Favorita: a few outlier cells reach ~1,500% WAPE, so the colour scale is capped at the 95th percentile
        z_kw: dict = {}
        hm_caption = "Click a cell, then wait a moment for the Forecast explorer to open."
        if ds == "favorita" and hm["WAPE"].notna().any():
            z_cap = float(np.nanpercentile(hm["WAPE"], 95))
            z_kw = {"zmin": 0.0, "zmax": z_cap}
            hm_caption += (
                f" Colours are capped at the 95th percentile of cell WAPE ({z_cap:.0f}%); darker cells may be higher. "
                "Hover shows the real value."
            )
        st.caption(hm_caption)

        fig_hm = go.Figure(
            go.Heatmap(
                z=piv.to_numpy(),
                x=col_cats,
                y=row_cats,
                colorscale="Blues_r" if st.session_state.get("dark_mode") else "Blues",
                colorbar=dict(title="WAPE (%)"),
                hoverinfo="skip",
                **z_kw,
            )
        )
        # A transparent scatter layer on the cell centres: heatmap traces cannot be selected, scatter points can.
        cells = hm.dropna(subset=["WAPE"])
        fig_hm.add_trace(
            go.Scatter(
                x=cells[col_dim],
                y=cells[row_dim],
                mode="markers",
                marker=dict(size=18, opacity=0),
                selected=dict(marker=dict(opacity=0)),
                unselected=dict(marker=dict(opacity=0)),
                customdata=cells["WAPE"],
                hovertemplate=f"{row_dim}: %{{y}}<br>{col_dim}: %{{x}}<br>WAPE: %{{customdata:.1f}}%<extra></extra>",
                showlegend=False,
            )
        )
        fig_hm = _apply_layout(fig_hm, "", height=520 if ds == "favorita" else 380)
        fig_hm.update_xaxes(type="category", categoryorder="array", categoryarray=col_cats)
        fig_hm.update_yaxes(type="category", categoryorder="array", categoryarray=row_cats, autorange="reversed")
        fig_hm.update_layout(showlegend=False, margin=dict(l=16, r=16, t=24, b=16))

        event = st.plotly_chart(
            fig_hm,
            width="stretch",
            on_select="rerun",
            selection_mode="points",
            key=f"err_heatmap_{ds}", theme=None)
        pts = []
        try:
            pts = list(event.selection.points)  # type: ignore[union-attr]
        except Exception:
            pts = []
        if pts:
            r_val, c_val = str(pts[0].get("y")), str(pts[0].get("x"))
            in_cell = df[(df[row_dim].astype(str) == r_val) & (df[col_dim].astype(str) == c_val)]
            if not in_cell.empty:
                # one series for the cell: the one with the largest total absolute error
                top_sid = str(in_cell.groupby("series_id", observed=True)["abs_err"].sum().idxmax())
                st.session_state["pending_series"] = {"dataset": ds, "series_id": top_sid}
                st.switch_page("app_pages/explorer.py")

# Top 20 series with click-through to Explorer (the main drill-down)
st.subheader("Top 20 series by absolute error")
st.caption("Click Open to inspect a series in the Forecast explorer.")
ser_err = (
    df.groupby("series_id", observed=True, as_index=False)
    .agg(y=("y", "sum"), yhat=("yhat", "sum"), abs_err=("abs_err", "sum"))
)
ser_err = ser_err[ser_err["y"] > 0].copy()
ser_err["WAPE"] = ser_err["abs_err"] / ser_err["y"]
ser_err["bias"] = ser_err["yhat"] / ser_err["y"]
worst20 = ser_err.sort_values("abs_err", ascending=False).head(20).reset_index(drop=True)

for idx, r in worst20.iterrows():
    sid_i = str(r["series_id"])
    label = series_label_for_id(meta, sid_i, ds)
    cols = st.columns([3, 1.5, 1.5, 1.5, 1])
    cols[0].markdown(f"**{label}** (`{sid_i}`)")
    cols[1].write(f"WAPE: {r['WAPE']*100:.1f}%")
    cols[2].write(f"Abs err: {r['abs_err']:,.0f}")
    cols[3].write(f"Bias: {r['bias']:.2f}")
    if cols[4].button("Open", key=f"open_err_{sid_i}_{idx}"):
        # applied by the sidebar at the top of the next run, before the select boxes exist
        st.session_state["pending_series"] = {"dataset": ds, "series_id": sid_i}
        st.switch_page("app_pages/explorer.py")

render_how_to_read("errors")
