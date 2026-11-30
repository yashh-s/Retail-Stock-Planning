"""Method and rules: 14-day forecasting rule, splits, metrics, column audit, and limitations."""
from __future__ import annotations

import streamlit as st

from app.core.data import format_date, load_manifest, load_split_summary
from app.core.ui import render_how_to_read, render_page_header

ds = st.session_state["dataset"]

render_page_header(
    "Method and rules",
    "How was this built, and why can the numbers be trusted?",
    ds,
    ignores_series=True,
)

st.subheader("The 14-day decision rule")
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.markdown("**1. Cutoff: end of day `t - 14`**")
        st.caption("All sales-based features (lags, rolling means, store aggregates) stop at `t - 14`. Fake zeros (`valid == False`) are treated as missing, never 0.")
with c2:
    with st.container(border=True):
        st.markdown("**2. Known in advance**")
        st.caption("Only calendar features (`dow`, `month`, `day_of_month`), holidays, and planned promotions (`onpromotion`) are read for day `t`.")
with c3:
    with st.container(border=True):
        st.markdown("**3. Target day `t`**")
        st.caption("The model predicts `yhat`, and the stocking rule sets `q = k * yhat` using `k` fixed on validation data.")

split = load_split_summary(ds)
manifest = load_manifest(ds)
if split:
    st.subheader("Chronological splits")
    s1, s2, s3 = st.columns(3)
    s1.metric("Train", format_date(split["train_start"]), delta=f"to {format_date(split['train_end'])}", delta_color="off", border=True)
    s2.metric("Validation", format_date(split["val_start"]), delta=f"to {format_date(split['val_end'])} ({split['n_val']}d)", delta_color="off", border=True)
    s3.metric("Test (used once)", format_date(split["test_start"]), delta=f"to {format_date(split['test_end'])} ({split['n_test']}d)", delta_color="off", border=True)
    st.caption(f"Series evaluated: **{split['n_series']:,}** · Series excluded: **{split.get('n_series_excluded', 0)}**")

st.subheader("Evaluation formulas")
st.latex(r"\text{WAPE} = \frac{\sum |y - \hat{y}|}{\sum y}")
st.latex(r"\text{NSC} = \frac{c_u \sum \max(y - q, 0) + c_o \sum \max(q - y, 0)}{\sum y}")

st.subheader("Column audit (Favorita v1)")
audit_rows = [
    {"Column / Group": "lag_14, lag_21, lag_28, lag_35, lag_364", "Type": "Outcome-like, lagged", "Rule": "Sales at or before t - 14 (invalid days -> NaN)"},
    {"Column / Group": "roll_mean_14_28, roll_std_14_28, roll_mean_14_90", "Type": "Outcome-like, lagged", "Rule": "Rolling stats ending at t - 14"},
    {"Column / Group": "days_since_last_sale, last_active_level", "Type": "Outcome-like, lagged", "Rule": "Restart memory as of t - 14"},
    {"Column / Group": "store_lag_14, cityfam_lag_14", "Type": "Outcome-like, lagged", "Rule": "Store and city-family totals on t - 14"},
    {"Column / Group": "dow, month, day_of_month, is_holiday", "Type": "Known in advance", "Rule": "Calendar and public holidays for day t"},
    {"Column / Group": "onpromotion", "Type": "Known in advance (assumption)", "Rule": "Planned promotions; NaN before 2014-04-01"},
    {"Column / Group": "store_nbr, family, type, cluster, city", "Type": "Static", "Rule": "Fixed store and product labels"},
]
st.dataframe(audit_rows, use_container_width=True, hide_index=True)

st.subheader("Limitations")
st.markdown(
    "- **Single cost ratio across all products:** The planner applies one `c_u : c_o` ratio across all families, whereas perishable and non-perishable items have different holding costs in practice.\n"
    "- **Safety multiplier vs quantile models:** The interactive ratio slider interpolates `k(tau)` from `k_table.csv` on the point-forecast XGBoost model. Dedicated quantile models (`xgbq50`, `xgbq75`, `xgbq90`) are reported in `test_scores.csv` at 1:1, 3:1, and 9:1.\n"
    "- **Association vs causation:** Promotion what-if sweeps reflect learned historical associations, not causal lift."
)

if manifest:
    with st.expander("Run manifest", expanded=False):
        st.json({"mode": manifest.get("mode"), "timestamp": manifest.get("timestamp"), "git": manifest.get("git"), "versions": manifest.get("versions")})

render_how_to_read("method")
