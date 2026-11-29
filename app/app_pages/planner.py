"""Stocking planner: cost trade-off, safety multiplier k, and policy comparison."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.charts import k_curve_chart, policy_units_bar_chart
from app.core.data import (
    load_k_curves,
    load_k_table,
    load_policy_preds,
    load_series_meta,
    load_test_scores,
    series_label_for_id,
)
from app.core.glossary import TOOLTIPS
from app.core.stocking import interpolate_k, parse_ratio, stocking_summary
from app.core.ui import check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]
ratio_label = st.session_state["cost_ratio"]

render_page_header(
    "Stocking planner",
    "If a lost sale costs c_u and a leftover unit costs c_o, how much should we stock, and what does it save?",
    ds,
)

if not check_dataset_ready(ds):
    st.stop()

sid = st.session_state.get("series_id")
meta = load_series_meta(ds)
preds = load_policy_preds(ds)
k_table = load_k_table(ds)
curves = load_k_curves(ds)
scores = load_test_scores(ds)

# Scope and custom cost weights
c_u, c_o = parse_ratio(ratio_label)
with st.expander("Custom cost weights (c_u and c_o)", expanded=False):
    use_custom = st.checkbox("Override sidebar ratio with custom c_u and c_o", value=False)
    cc1, cc2 = st.columns(2)
    custom_cu = cc1.number_input("Cost of a lost sale (c_u)", min_value=0.1, max_value=100.0, value=float(c_u), step=0.5)
    custom_co = cc2.number_input("Cost of a leftover unit (c_o)", min_value=0.1, max_value=100.0, value=float(c_o), step=0.5)
    if use_custom:
        c_u, c_o = float(custom_cu), float(custom_co)

k_val, tau_val, cap_warn = interpolate_k(k_table, c_u, c_o, model="xgb")
if cap_warn:
    st.warning(cap_warn)

scope = st.segmented_control(
    "Scope",
    options=["This series", "This store", "All series"],
    default="This series",
    key="planner_scope",
) or "This series"

if scope == "This series" and sid:
    sub = preds[preds["series_id"] == sid].copy()
    scope_label = series_label_for_id(meta, sid, ds)
elif scope == "This store" and sid and not meta.empty:
    store_col = "store_nbr" if ds == "favorita" else "store_id"
    store_val = meta.loc[meta["series_id"] == sid, store_col].iloc[0]
    store_sids = set(meta.loc[meta[store_col] == store_val, "series_id"])
    sub = preds[preds["series_id"].isin(store_sids)].copy()
    scope_label = f"Store {store_val} ({len(store_sids)} series)"
else:
    sub = preds.copy()
    scope_label = f"All {preds['series_id'].nunique():,} series"

# Headline evaluation uses in_baseline rows when available, matching test_scores.csv
if "in_baseline" in sub.columns and sub["in_baseline"].any():
    sub_eval = sub[sub["in_baseline"]].copy()
else:
    sub_eval = sub.copy()

y_arr = sub_eval["y"].to_numpy(dtype=float)
yhat_arr = sub_eval["yhat"].to_numpy(dtype=float)
q_policy = k_val * yhat_arr

naive_stats = stocking_summary(y_arr, yhat_arr, yhat_arr, c_u, c_o)
pol_stats = stocking_summary(y_arr, yhat_arr, q_policy, c_u, c_o)

nsc_diff = pol_stats["nsc"] - naive_stats["nsc"]
pct_save = (-nsc_diff / naive_stats["nsc"] * 100.0) if naive_stats["nsc"] > 0 else 0.0

st.caption(
    f"Scope: **{scope_label}** · Target service level **τ = {tau_val:.2f}** · "
    f"Validation safety multiplier **k = {k_val:.2f}** *(k is fixed on validation data; the test window is never used to choose it.)*"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "NSC: Stock with safety factor (q = k · yhat)",
    f"{pol_stats['nsc']:.3f}",
    delta=f"{nsc_diff:+.3f} ({pct_save:+.1f}% vs q = yhat)",
    delta_color="inverse",
    help=TOOLTIPS["nsc"],
    border=True,
)
m2.metric(
    "NSC: Stock the forecast (q = yhat)",
    f"{naive_stats['nsc']:.3f}",
    delta="Baseline policy",
    delta_color="off",
    help=TOOLTIPS["nsc"],
    border=True,
)
m3.metric(
    "Lost sales vs leftovers (units)",
    f"{pol_stats['lost_units']:,.0f} lost",
    delta=f"{pol_stats['leftover_units']:,.0f} leftover",
    delta_color="off",
    help="Total shortfall units (y > q) and excess units (q > y) under q = k * yhat.",
    border=True,
)
m4.metric(
    "Coverage (days y <= q)",
    f"{pol_stats['coverage'] * 100:.1f}%",
    delta=f"Target τ = {tau_val * 100:.1f}%",
    delta_color="off",
    help=TOOLTIPS["coverage"],
    border=True,
)

# Reference note on 9:1 quantile model if present
if ratio_label == "9:1" and not use_custom:
    pol_9 = scores[(scores["model"] == "policy") & (scores["ratio"] == "9:1")]
    if not pol_9.empty:
        q90_nsc = float(pol_9["NSC"].iloc[0])
        st.info(
            f"Report 9:1 reference: the quantile model (`xgbq90`, Method C) achieves test NSC **{q90_nsc:.3f}** "
            f"across all series (saved in `q_9to1`), compared with **{float(scores[(scores['model']=='xgb') & (scores['method']=='B') & (scores['ratio']=='9:1')]['NSC'].iloc[0]):.3f}** for `q = k · yhat`."
        )

ch1, ch2 = st.columns(2)
with ch1:
    if curves is not None and not curves.empty:
        nearest_ratio = min(
            k_table[k_table["model"] == "xgb"].itertuples(),
            key=lambda r: abs(r.tau - tau_val),
        ).ratio
        st.plotly_chart(
            k_curve_chart(
                curves,
                nearest_ratio,
                k_val,
                f"Validation cost curve at {nearest_ratio}: k = {k_val:.2f} minimizes NSC",
            ),
            use_container_width=True,
        )
    else:
        st.info("Validation k-curves file (`k_curves.csv`) is not available.")

with ch2:
    st.plotly_chart(
        policy_units_bar_chart(
            naive_stats["lost_units"],
            naive_stats["leftover_units"],
            pol_stats["lost_units"],
            pol_stats["leftover_units"],
            "Lost sales fall as safety stock rises",
        ),
        use_container_width=True,
    )

with st.expander("Stocking plan table", expanded=False):
    plan_df = sub_eval[["series_id", "date", "y", "yhat"]].copy()
    plan_df["decision_date"] = (plan_df["date"] - pd.Timedelta(days=14)).dt.strftime("%Y-%m-%d")
    plan_df["date"] = plan_df["date"].dt.strftime("%Y-%m-%d")
    plan_df["q"] = (k_val * plan_df["yhat"]).round(2)
    plan_df["yhat"] = plan_df["yhat"].round(2)
    plan_df = plan_df[["series_id", "date", "decision_date", "yhat", "q", "y"]].sort_values(["series_id", "date"])
    st.dataframe(plan_df.head(500), use_container_width=True, hide_index=True)
    st.download_button(
        "Download stocking plan CSV",
        data=plan_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ds}_stocking_plan_{scope.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

render_how_to_read("planner")
