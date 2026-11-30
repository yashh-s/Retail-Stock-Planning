"""What-if simulator: live XGBoost re-forecast on known-in-advance inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.core.charts import promo_sweep_chart
from app.core.data import (
    format_date,
    load_features_test,
    load_k_table,
    load_policy_preds,
    load_series_meta,
    series_label_for_id,
)
from app.core.glossary import FEATURE_GROUPS
from app.core.model import load_xgb_bundle, predict_xgb
from app.core.stocking import interpolate_k, parse_ratio
from app.core.ui import check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]
ratio = st.session_state["cost_ratio"]

render_page_header(
    "What-if simulator",
    "How would the forecast change if this day had a promotion or a holiday?",
    ds,
)

if not check_dataset_ready(ds):
    st.stop()

sid = st.session_state.get("series_id")
if not sid:
    st.warning("Select a store and product in the sidebar.")
    st.stop()

feats = load_features_test(ds)
preds = load_policy_preds(ds)
meta = load_series_meta(ds)
k_table = load_k_table(ds)
bundle = load_xgb_bundle(ds)

series_feats = feats[feats["series_id"] == sid].sort_values("date").copy()
series_preds = preds[preds["series_id"] == sid].sort_values("date").copy()

if series_feats.empty or bundle is None:
    st.info("Feature rows or live model not available for this series.")
    st.stop()

c_u, c_o = parse_ratio(ratio)
k_val, _, _ = interpolate_k(k_table, c_u, c_o, model="xgb")

dates = list(series_feats["date"])
sel_date = st.selectbox(
    "Target day (t)",
    options=dates,
    index=len(dates) // 2,
    format_func=format_date,
)
decision_date = pd.Timestamp(sel_date) - pd.Timedelta(days=14)
st.caption(f"Decision made at end of **{format_date(decision_date)}** (*t - 14*). Past-sales features are locked.")

row = series_feats[series_feats["date"] == sel_date].iloc[[0]].copy()
orig_yhat_arr = series_preds.loc[series_preds["date"] == sel_date, "yhat"]
orig_yhat = float(orig_yhat_arr.iloc[0]) if not orig_yhat_arr.empty else float(predict_xgb(bundle, row)[0])

known_cols = (
    ["onpromotion", "is_holiday"]
    if ds == "favorita"
    else [c for c in ["snap", "sell_price", "price_chg_4w", "event_Cultural", "event_National", "event_Religious", "event_Sporting"] if c in row.columns]
)

with st.form("what_if_form"):
    st.subheader("Editable known-in-advance inputs")
    edited_vals: dict[str, float | int] = {}
    cols = st.columns(min(len(known_cols), 3))
    for i, col_name in enumerate(known_cols):
        cur_val = row[col_name].iloc[0]
        with cols[i % len(cols)]:
            if col_name == "onpromotion":
                max_promo = int(max(10, series_feats["onpromotion"].max() if series_feats["onpromotion"].notna().any() else 10))
                edited_vals[col_name] = st.number_input(
                    "Items on promotion",
                    min_value=0,
                    max_value=max(500, max_promo * 2),
                    value=int(0 if pd.isna(cur_val) else cur_val),
                    step=1,
                )
            elif col_name in ("is_holiday", "snap") or col_name.startswith("event_"):
                edited_vals[col_name] = int(
                    st.checkbox(col_name.replace("_", " ").title(), value=bool(int(cur_val) if not pd.isna(cur_val) else 0))
                )
            else:
                edited_vals[col_name] = st.number_input(
                    col_name,
                    value=float(0.0 if pd.isna(cur_val) else cur_val),
                    step=0.05,
                )
    submitted = st.form_submit_button("Re-forecast", type="primary", icon=":material/play_arrow:")

edited_row = row.copy()
for k_col, v_val in edited_vals.items():
    edited_row[k_col] = v_val

with st.spinner("Running live XGBoost prediction..."):
    new_yhat = float(predict_xgb(bundle, edited_row)[0])

diff_units = new_yhat - orig_yhat
diff_pct = (diff_units / orig_yhat * 100.0) if orig_yhat > 0 else 0.0
new_q = k_val * new_yhat

m1, m2, m3, m4 = st.columns(4)
m1.metric("Original forecast (yhat)", f"{orig_yhat:,.1f}", border=True)
m2.metric("New forecast (yhat)", f"{new_yhat:,.1f}", delta=f"{diff_units:+,.1f} units", border=True)
m3.metric("Change (%)", f"{diff_pct:+.1f}%", border=True)
m4.metric(f"New stock q ({ratio}, k={k_val:.2f})", f"{new_q:,.1f}", border=True)

if "onpromotion" in row.columns:
    max_p = int(max(10, series_feats["onpromotion"].fillna(0).max()))
    grid = np.unique(np.linspace(0, max_p, num=min(max_p + 1, 25), dtype=int))
    sweep_rows = pd.concat([edited_row] * len(grid), ignore_index=True)
    sweep_rows["onpromotion"] = grid
    with st.spinner("Computing promotion sweep..."):
        sweep_yhat = predict_xgb(bundle, sweep_rows)
    sweep_df = pd.DataFrame({"promo": grid, "yhat": sweep_yhat})
    st.plotly_chart(
        promo_sweep_chart(
            sweep_df,
            float(edited_vals.get("onpromotion", 0)),
            f"{series_label_for_id(meta, sid, ds)}: model response across promotion counts",
        ),
        use_container_width=True,
    )
    st.caption(
        "Note: This curve shows the model's learned response, not a proven causal effect "
        "(in historical data, promotions coincide with high-demand seasons)."
    )

# Locked past-sales features
locked_cols = [
    c for c in bundle["features"]
    if c not in known_cols and FEATURE_GROUPS.get(c) in ("Recent sales", "Long memory", "Store aggregates")
]
if locked_cols:
    with st.expander("Known from sales up to t - 14, so these cannot change", expanded=False):
        locked_df = row[locked_cols].T.reset_index()
        locked_df.columns = ["Feature", "Value (locked at t - 14)"]
        st.dataframe(locked_df, use_container_width=True, hide_index=True)

render_how_to_read("what_if")
