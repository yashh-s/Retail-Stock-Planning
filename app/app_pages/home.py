"""Home page: system overview, headline test metrics, and daily totals."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.charts import daily_totals_chart
from app.core.data import (
    daily_totals,
    headline_series_ids,
    format_date,
    load_policy_preds,
    load_split_summary,
    load_test_scores,
)
from app.core.glossary import TOOLTIPS
from app.core.stocking import interpolate_k, parse_ratio
from app.core.ui import bordered_metric, check_dataset_ready, render_how_to_read, render_page_header
from app.core.data import load_k_table

ds = st.session_state["dataset"]
ratio = st.session_state["cost_ratio"]

render_page_header(
    "Home",
    "What does this system do, and how well does it forecast and plan stock 14 days ahead?",
    ds,
    ignores_series=True,
)

if not check_dataset_ready(ds):
    st.stop()

scores = load_test_scores(ds)
split = load_split_summary(ds)
preds = load_policy_preds(ds)
k_table = load_k_table(ds)

c_u, c_o = parse_ratio(ratio)
k_val, tau_val, _ = interpolate_k(k_table, c_u, c_o, model="xgb")

# Headline WAPE from test_scores (method A, xgb vs wkmean4)
xgb_a = scores[(scores["model"] == "xgb") & (scores["method"] == "A") & (scores["ratio"] == ratio)]
wk_a = scores[(scores["model"] == "wkmean4") & (scores["method"] == "A") & (scores["ratio"] == ratio)]
xgb_b = scores[(scores["model"] == "xgb") & (scores["method"] == "B") & (scores["ratio"] == ratio)]

xgb_wape = float(xgb_a["WAPE"].iloc[0]) if not xgb_a.empty else 0.0
wk_wape = float(wk_a["WAPE"].iloc[0]) if not wk_a.empty else xgb_wape
wape_diff_pp = (xgb_wape - wk_wape) * 100.0

nsc_naive = float(xgb_a["NSC"].iloc[0]) if not xgb_a.empty else 0.0
nsc_tuned = float(xgb_b["NSC"].iloc[0]) if not xgb_b.empty else 0.0
nsc_diff = nsc_tuned - nsc_naive

n_series = len(headline_series_ids(ds))  # series with at least one in_baseline row (the headline set)
test_start = format_date(split["test_start"]) if split else format_date(preds["date"].min())
n_test = split["n_test"] if split else preds["date"].nunique()

with st.container(border=True):
    st.markdown(
        "**Start here**\n"
        "1. Pick a **dataset** and a **cost ratio** (how much a lost sale costs compared with a leftover unit) "
        "in the row at the top.\n"
        "2. Open **Forecast explorer** to see the forecast, the recommended stock and what really sold for one product.\n"
        "3. Use **What-if simulator** to change promotions or holidays (Favorita) or price, SNAP days and events "
        "(Walmart) and watch the model re-forecast."
    )
    st.caption(
        "The What-if and Why-this-forecast pages run the trained XGBoost model live on your inputs; "
        "they are not precomputed charts."
    )

col1, col2, col3, col4 = st.columns(4)
with col1:
    bordered_metric(st, 
        "Final model test WAPE",
        f"{xgb_wape * 100:.1f}%",
        delta=f"{wape_diff_pp:+.1f} pp vs wkmean4",
        delta_color="inverse",
        help=TOOLTIPS["wape"],
    )
with col2:
    bordered_metric(st, 
        f"NSC at {ratio} (q = k · yhat)",
        f"{nsc_tuned:.3f}",
        delta=f"{nsc_diff:+.3f} vs q = yhat ({nsc_naive:.3f})",
        delta_color="inverse",
        help=TOOLTIPS["nsc"],
    )
with col3:
    bordered_metric(st, 
        "Series scored",
        f"{n_series:,}",
        help="Series with at least one headline (in_baseline) test row: the series every test score covers.",
    )
test_end = format_date(split["test_end"]) if split else format_date(preds["date"].max())
with col4:
    with st.container(border=True):
        st.metric("Test window", f"{n_test} days", help="Held-out test period, evaluated once.")
        st.caption(f"{test_start} – {test_end}")

daily = daily_totals(ds)
st.plotly_chart(
    daily_totals_chart(
        daily,
        f"Total daily sales vs forecast across all {n_series:,} series (k = {k_val:.2f} at {ratio})",
    ),
    width="stretch", theme=None)

st.subheader("Where to next")
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.markdown("**Plan stock for a product**")
        st.caption("Inspect daily forecasts, safety stock q, and promotion/holiday overlays.")
        st.page_link("app_pages/explorer.py", label="Open Forecast explorer", icon=":material/show_chart:")
with c2:
    with st.container(border=True):
        st.markdown("**See why the model predicts this**")
        st.caption("Decompose any single forecast into feature contributions.")
        st.page_link("app_pages/explain.py", label="Open Why this forecast", icon=":material/waterfall_chart:")
with c3:
    with st.container(border=True):
        st.markdown("**Compare all models**")
        st.caption("Review test WAPE, stocking cost, fit time, and model size.")
        st.page_link("app_pages/leaderboard.py", label="Open Model leaderboard", icon=":material/leaderboard:")

render_how_to_read("home")
