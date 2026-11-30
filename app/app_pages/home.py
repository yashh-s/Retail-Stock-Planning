"""Home page: system overview, headline test metrics, and daily totals."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.charts import daily_totals_chart
from app.core.data import (
    format_date,
    load_policy_preds,
    load_split_summary,
    load_test_scores,
)
from app.core.glossary import TOOLTIPS
from app.core.stocking import interpolate_k, parse_ratio
from app.core.ui import check_dataset_ready, render_how_to_read, render_page_header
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

n_series = split["n_series"] if split else preds["series_id"].nunique()
n_excl = split.get("n_series_excluded", 0) if split else 0
test_start = format_date(split["test_start"]) if split else format_date(preds["date"].min())
n_test = split["n_test"] if split else preds["date"].nunique()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        "Final model test WAPE",
        f"{xgb_wape * 100:.1f}%",
        delta=f"{wape_diff_pp:+.1f} pp vs wkmean4",
        delta_color="inverse",
        help=TOOLTIPS["wape"],
        border=True,
    )
with col2:
    st.metric(
        f"NSC at {ratio} (q = k · yhat)",
        f"{nsc_tuned:.3f}",
        delta=f"{nsc_diff:+.3f} vs q = yhat ({nsc_naive:.3f})",
        delta_color="inverse",
        help=TOOLTIPS["nsc"],
        border=True,
    )
with col3:
    st.metric(
        "Series evaluated",
        f"{n_series:,}",
        delta=f"{n_excl} excluded",
        delta_color="off",
        help="Total store x product series in the test window.",
        border=True,
    )
with col4:
    st.metric(
        "Test window",
        test_start,
        delta=f"{n_test} days",
        delta_color="off",
        help="Held-out test period evaluated once.",
        border=True,
    )

daily = (
    preds.groupby("date", as_index=False)[["y", "yhat"]]
    .sum()
    .sort_values("date")
)
st.plotly_chart(
    daily_totals_chart(
        daily,
        f"Total daily sales vs forecast across all {n_series:,} series (k = {k_val:.2f} at {ratio})",
    ),
    use_container_width=True,
)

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
