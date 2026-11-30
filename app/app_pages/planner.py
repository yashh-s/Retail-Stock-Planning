"""Stocking planner: cost trade-off, safety multiplier k, and policy comparison."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.charts import k_curve_chart, policy_units_bar_chart
from app.core.data import (
    all_series_summary,
    headline_series_ids,
    load_k_curves,
    load_k_table,
    headline_preds,
    rows_for_series,
    series_preds,
    load_series_meta,
    load_test_scores,
    series_label_for_id,
)
from app.core.glossary import TOOLTIPS
from app.core.stocking import interpolate_k, parse_ratio, stocking_summary
from app.core.ui import bordered_metric, check_dataset_ready, render_how_to_read, render_page_header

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

# Frozen report policy: 1:1 and 3:1 -> q = k * yhat (method B); 9:1 -> saved q_9to1 (xgbq90, method C).
# Any other ratio (or custom weights) uses method B.
FROZEN = {"1:1": None, "3:1": None, "9:1": "q_9to1"}
frozen = (not use_custom) and ratio_label in FROZEN
saved_q_col = FROZEN.get(ratio_label) if frozen else None
if not frozen:
    shown = f"c_u = {c_u:g}, c_o = {c_o:g}" if use_custom else ratio_label
    st.caption(
        f"Only 1:1, 3:1 and 9:1 are frozen report ratios; at {shown} the planner uses q = k · yhat (method B)."
    )

scope = st.radio(
    "Scope",
    options=["This series", "This store", "All series"],
    horizontal=True,
    key="planner_scope",
)

if scope == "This series" and sid:
    sub_all = series_preds(ds, sid)  # cached small copy
    scope_label = series_label_for_id(meta, sid, ds)
elif scope == "This store" and sid and not meta.empty:
    store_col = "store_nbr" if ds == "favorita" else "store_id"
    store_val = meta.loc[meta["series_id"] == sid, store_col].iloc[0]
    store_sids = set(meta.loc[meta[store_col] == store_val, "series_id"]) & set(headline_series_ids(ds))
    sub_all = rows_for_series(ds, tuple(sorted(store_sids)))  # cached copy of the store's rows
    scope_label = f"Store {store_val} ({len(store_sids)} series)"
else:
    scope = "All series"
    sub_all = None  # the all-series numbers come from the cached summary; the table from headline_preds
    scope_label = f"All {len(headline_series_ids(ds)):,} series"

# Headline evaluation uses in_baseline rows, matching test_scores.csv
if sub_all is None:
    sub_eval = headline_preds(ds)  # shared, read-only, already sorted by (series_id, date)
elif "in_baseline" in sub_all.columns and sub_all["in_baseline"].any():
    sub_eval = sub_all[sub_all["in_baseline"]]
else:
    sub_eval = sub_all

if scope == "All series":  # the heavy case: cached by (dataset, cost weights, k, policy column)
    _all = all_series_summary(ds, float(c_u), float(c_o), float(k_val), saved_q_col)
    naive_stats, k_stats = _all["naive"], _all["k"]
    saved_stats = _all.get("saved")
else:
    y_arr = sub_eval["y"].to_numpy(dtype=float)
    yhat_arr = sub_eval["yhat"].to_numpy(dtype=float)
    naive_stats = stocking_summary(y_arr, yhat_arr, yhat_arr, c_u, c_o)
    k_stats = stocking_summary(y_arr, yhat_arr, k_val * yhat_arr, c_u, c_o)
    saved_stats = (
        stocking_summary(y_arr, yhat_arr, sub_eval[saved_q_col].to_numpy(dtype=float), c_u, c_o)
        if saved_q_col and saved_q_col in sub_eval.columns
        else None
    )

if saved_q_col and saved_stats is None:
    st.warning(f"`{saved_q_col}` is missing from policy_test_preds.parquet; showing q = k · yhat instead.")
    saved_q_col = None
use_saved = saved_q_col is not None
pol_stats = saved_stats if use_saved else k_stats
pol_name = "q_9to1 (xgbq90)" if use_saved else "k·yhat"


def _cost_words(name: str, a: float, b: float, other: str) -> str:
    d = a - b
    if abs(d) < 5e-4:
        return f"{name} costs the same as {other}"
    return f"{name} costs {abs(d):.3f} {'more' if d > 0 else 'less'} than {other}"


st.caption(
    f"Scope: **{scope_label}** · Target service level **τ = {tau_val:.2f}** · "
    f"Validation safety multiplier **k = {k_val:.2f}** *(k is fixed on validation data; the test window is never used to choose it.)*"
)

if not use_saved and scope != "All series" and k_stats["nsc"] > naive_stats["nsc"]:
    st.caption("k is tuned on all series; for a single series it can cost more. Use All series for the headline result.")

cols = st.columns(5 if use_saved else 4)
if use_saved:
    bordered_metric(
        cols[0],
        "NSC, frozen policy",
        f"{pol_stats['nsc']:.3f}",
        delta=_cost_words("q_9to1", pol_stats["nsc"], naive_stats["nsc"], "q = yhat"),
        delta_color="off",
        help="Normalized stocking cost of the frozen 9:1 report policy: q = q_9to1, the saved xgbq90 quantile "
        "forecast (method C). " + TOOLTIPS["nsc"],
    )
    bordered_metric(
        cols[1],
        "NSC with k",
        f"{k_stats['nsc']:.3f}",
        delta=_cost_words("k·yhat", k_stats["nsc"], pol_stats["nsc"], "q_9to1"),
        delta_color="off",
        help="Comparison: stock the point forecast times the validation safety factor, q = k · yhat (method B). "
        + TOOLTIPS["nsc"],
    )
    rest = cols[2:]
else:
    bordered_metric(
        cols[0],
        "NSC with k",
        f"{k_stats['nsc']:.3f}",
        delta=_cost_words("k·yhat", k_stats["nsc"], naive_stats["nsc"], "q = yhat"),
        delta_color="off",
        help="Normalized stocking cost when stocking the forecast times the validation safety factor, "
        "q = k · yhat (method B). " + TOOLTIPS["nsc"],
    )
    rest = cols[1:]
bordered_metric(
    rest[0],
    "NSC at q = yhat",
    f"{naive_stats['nsc']:.3f}",
    delta="Baseline policy",
    delta_color="off",
    help="Normalized stocking cost when stocking exactly the forecast, q = yhat (method A). " + TOOLTIPS["nsc"],
)
bordered_metric(
    rest[1],
    "Lost vs leftover units",
    f"{pol_stats['lost_units']:,.0f} lost",
    delta=f"{pol_stats['leftover_units']:,.0f} leftover",
    delta_color="off",
    help=f"Total shortfall units (y > q) and excess units (q > y) under q = {pol_name}.",
)
bordered_metric(
    rest[2],
    "Coverage (y <= q)",
    f"{pol_stats['coverage'] * 100:.1f}%",
    delta=f"Target τ = {tau_val * 100:.1f}%",
    delta_color="off",
    help=f"Share of days with y <= q under q = {pol_name}. " + TOOLTIPS["coverage"],
)

if use_saved:
    pol_9 = scores[(scores["model"] == "policy") & (scores["ratio"] == "9:1")]
    xgb_b9 = scores[(scores["model"] == "xgb") & (scores["method"] == "B") & (scores["ratio"] == "9:1")]
    if not pol_9.empty and not xgb_b9.empty:
        st.info(
            "At 9:1 the frozen report policy is the quantile model `xgbq90` (method C): the stock is the saved "
            f"`q_9to1` column. Report test NSC across all series: **{float(pol_9['NSC'].iloc[0]):.3f}** for "
            f"`q_9to1`, compared with **{float(xgb_b9['NSC'].iloc[0]):.3f}** for `q = k · yhat`."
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
            width="stretch",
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
            f"Lost sales and leftovers: q = yhat vs q = {pol_name}",
        ),
        width="stretch",
    )

def _plan_table(src: pd.DataFrame, k: float, q_col: str | None) -> pd.DataFrame:
    """q follows the policy shown above: the saved column (9:1) or k * yhat."""
    plan = src[["series_id", "date", "y", "yhat"] + ([q_col] if q_col else [])].copy()
    plan["decision_date"] = (plan["date"] - pd.Timedelta(14, unit="D")).dt.strftime("%Y-%m-%d")
    plan["date"] = plan["date"].dt.strftime("%Y-%m-%d")
    plan["q"] = (plan[q_col] if q_col else k * plan["yhat"]).round(2)
    plan["yhat"] = plan["yhat"].round(2)
    return plan[["series_id", "date", "decision_date", "yhat", "q", "y"]]


with st.expander("Stocking plan table", expanded=False):
    ordered = sub_eval if scope == "All series" else sub_eval.sort_values(["series_id", "date"])
    st.dataframe(_plan_table(ordered.head(500), k_val, saved_q_col), width="stretch", hide_index=True)
    st.caption(f"Showing the first 500 of {len(ordered):,} rows.")

    # The full CSV is built only on request (an all-series plan is hundreds of thousands of rows)
    csv_key = (ds, scope, sid if scope != "All series" else None, round(float(k_val), 4), round(float(c_u), 4), round(float(c_o), 4), saved_q_col)
    if st.button("Prepare CSV", key="plan_prepare_csv"):
        with st.spinner("Building the stocking plan CSV..."):
            st.session_state["plan_csv"] = (csv_key, _plan_table(ordered, k_val, saved_q_col).to_csv(index=False).encode("utf-8"))
    prepared = st.session_state.get("plan_csv")
    if prepared and prepared[0] == csv_key:
        st.download_button(
            "Download stocking plan CSV",
            data=prepared[1],
            file_name=f"{ds}_stocking_plan_{scope.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )
    else:
        st.caption("Click **Prepare CSV** to build the file for the current scope and cost ratio.")

render_how_to_read("planner")
