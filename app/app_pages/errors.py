"""Where it goes wrong (Analysis E): error breakdowns, bias, heatmap, and worst series."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app.core.charts import group_bias_chart, group_wape_chart
from app.core.data import (
    load_features_test,
    load_policy_preds,
    load_series_meta,
    series_label_for_id,
)
from app.core.glossary import TOOLTIPS
from app.core.ui import check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]

render_page_header(
    "Where it goes wrong",
    "For which stores, product families, and days is the forecast worst, and does it over- or under-forecast?",
    ds,
    ignores_series=True,
)

if not check_dataset_ready(ds):
    st.stop()

preds = load_policy_preds(ds)
meta = load_series_meta(ds)
feats = load_features_test(ds)

df = preds.merge(meta, on="series_id", how="left")
feat_cols = [c for c in ["dow", "is_holiday", "onpromotion", "days_since_last_sale", "snap"] if c in feats.columns]
if feat_cols:
    df = df.merge(feats[["series_id", "date"] + feat_cols], on=["series_id", "date"], how="left")

df["abs_err"] = np.abs(df["y"] - df["yhat"])
df["month"] = df["date"].dt.strftime("%Y-%m")
if "onpromotion" in df.columns:
    df["onpromotion_flag"] = np.where(df["onpromotion"].fillna(0) > 0, "Promo (>0)", "No promo (0)")
if "days_since_last_sale" in df.columns:
    df["restart_rows"] = np.where(df["days_since_last_sale"].fillna(0) > 7, "Restart (>7d gap)", "Active")

# Volume tier per series
series_vol = df.groupby("series_id", as_index=False)["y"].mean().rename(columns={"y": "mean_y"})
series_vol["volume_tier"] = pd.qcut(series_vol["mean_y"], q=4, labels=["Low", "Medium-Low", "Medium-High", "High"], duplicates="drop")
df = df.merge(series_vol[["series_id", "volume_tier"]], on="series_id", how="left")

overall_y = float(df["y"].sum())
overall_wape = float(df["abs_err"].sum() / overall_y) if overall_y > 0 else 0.0
overall_bias = float(df["yhat"].sum() / overall_y) if overall_y > 0 else 1.0

if ds == "favorita":
    breakdowns = {
        "Product family": "family",
        "Store": "store_nbr",
        "City": "city",
        "Store type": "type",
        "Cluster": "cluster",
        "Month": "month",
        "Day of week": "dow",
        "Holiday": "is_holiday",
        "Promotion": "onpromotion_flag",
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
        "SNAP day": "snap",
        "Volume tier": "volume_tier",
        "Restart rows": "restart_rows",
    }

avail_breakdowns = {k: v for k, v in breakdowns.items() if v in df.columns}
sel_label = st.segmented_control(
    "Break down error by",
    options=list(avail_breakdowns.keys()),
    default=list(avail_breakdowns.keys())[0],
) or list(avail_breakdowns.keys())[0]
group_col = avail_breakdowns[sel_label]

grp = (
    df.groupby(group_col, observed=True, as_index=False)
    .agg(y=("y", "sum"), yhat=("yhat", "sum"), abs_err=("abs_err", "sum"), rows=("y", "count"))
)
grp = grp[grp["y"] > 0].copy()
grp["WAPE"] = grp["abs_err"] / grp["y"]
grp["bias"] = grp["yhat"] / grp["y"]
grp = grp.rename(columns={group_col: "group"})

if group_col == "dow":
    dow_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    grp["group"] = grp["group"].map(lambda x: dow_map.get(int(x), str(x)))

worst_g = grp.sort_values("WAPE", ascending=False).iloc[0]
best_g = grp.sort_values("WAPE", ascending=True).iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Overall test WAPE", f"{overall_wape * 100:.1f}%", help=TOOLTIPS["wape"], border=True)
k2.metric("Overall bias (yhat / y)", f"{overall_bias:.2f}", help=TOOLTIPS["bias"], border=True)
k3.metric("Highest-error group", str(worst_g["group"]), delta=f"WAPE {worst_g['WAPE']*100:.1f}%", delta_color="off", border=True)
k4.metric("Lowest-error group", str(best_g["group"]), delta=f"WAPE {best_g['WAPE']*100:.1f}%", delta_color="off", border=True)

if ds == "favorita" and group_col == "month" and "2017-04" in set(grp["group"].astype(str)):
    apr = grp[grp["group"].astype(str) == "2017-04"].iloc[0]
    st.warning(
        f"**April 2017 effect:** WAPE rises to **{apr['WAPE']*100:.1f}%** (bias **{apr['bias']:.2f}**) "
        "because `lag_364` points back to the April 2016 earthquake demand spike."
    )

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        group_wape_chart(grp, overall_wape, f"Test WAPE by {sel_label.lower()}"),
        use_container_width=True,
    )
with c2:
    st.plotly_chart(
        group_bias_chart(grp, f"Forecast bias by {sel_label.lower()}"),
        use_container_width=True,
    )

# Store x Family (or Store x Dept) heatmap
row_dim = "store_nbr" if ds == "favorita" else "store_id"
col_dim = "family" if ds == "favorita" else "dept_id"
if row_dim in df.columns and col_dim in df.columns:
    st.subheader(f"{row_dim} x {col_dim} WAPE heatmap")
    hm = (
        df.groupby([row_dim, col_dim], observed=True, as_index=False)
        .agg(y=("y", "sum"), abs_err=("abs_err", "sum"))
    )
    hm["WAPE"] = np.where(hm["y"] > 0, hm["abs_err"] / hm["y"] * 100.0, np.nan)
    piv = hm.pivot(index=row_dim, columns=col_dim, values="WAPE")
    fig_hm = px.imshow(
        piv,
        color_continuous_scale="Blues",
        aspect="auto",
        labels=dict(color="WAPE (%)"),
    )
    fig_hm.update_layout(height=420, margin=dict(l=16, r=16, t=24, b=16))
    st.plotly_chart(fig_hm, use_container_width=True)

# Worst 20 series with click-through to Explorer
st.subheader("Worst 20 series (click Open to inspect in Forecast explorer)")
ser_err = (
    df.groupby("series_id", as_index=False)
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
        st.session_state["series_by_ds"][ds] = sid_i
        st.session_state["series_id"] = sid_i
        st.switch_page("app_pages/explorer.py")

render_how_to_read("errors")
