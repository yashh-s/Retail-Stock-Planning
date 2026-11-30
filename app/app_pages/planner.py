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
# Custom weights use method B.
FROZEN = {"1:1": None, "3:1": None, "9:1": "q_9to1"}
frozen = (not use_custom) and ratio_label in FROZEN
saved_q_col = FROZEN.get(ratio_label) if frozen else None
if not frozen:
    st.caption(
        f"Custom costs (lost sale {c_u:g} : leftover {c_o:g}) use the safety factor k = {k_val:.2f}, "
        "interpolated from the k values chosen on validation data."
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
    st.warning("The quantile model's stock quantities are missing from the saved predictions; using the safety factor instead.")
    saved_q_col = None
use_saved = saved_q_col is not None
pol_stats = saved_stats if use_saved else k_stats
QUANT_NAME = "Quantile model (90th-percentile forecast)"
pol_name = QUANT_NAME if use_saved else "Safety factor (k × forecast)"


def _saving(a: float, b: float) -> str:
    """Short, plain delta: how a policy's cost compares with a reference (a - b)."""
    d = a - b
    if abs(d) < 5e-4:
        return "same cost"
    return f"saves {abs(d):.3f}" if d < 0 else f"costs {d:.3f} more"


st.caption(
    f"Scope: **{scope_label}** · Target service level **τ = {tau_val:.2f}** · "
    f"Safety factor **k = {k_val:.2f}** *(k is fixed on validation data; the test window is never used to choose it.)*"
)

if scope != "All series":  # at every ratio: k (and the 9:1 policy) are set on all series, not this one
    st.caption("k is tuned on all series; for a single series it can cost more. Use All series for the headline result.")

cols = st.columns(5 if use_saved else 4)
if use_saved:
    bordered_metric(
        cols[0],
        "Cost with the quantile model",
        f"{pol_stats['nsc']:.3f}",
        delta=_saving(pol_stats["nsc"], naive_stats["nsc"]),
        delta_color="off",
        help="Stock = the quantile model's 90th-percentile forecast (the report's policy at 9:1). "
        "The change is compared with stocking exactly the forecast. " + TOOLTIPS["nsc"],
    )
    bordered_metric(
        cols[1],
        "Cost with safety factor",
        f"{k_stats['nsc']:.3f}",
        delta=_saving(k_stats["nsc"], pol_stats["nsc"]),
        delta_color="off",
        help="For comparison: stock = forecast × safety factor k. The change is compared with the quantile model. "
        + TOOLTIPS["nsc"],
    )
    rest = cols[2:]
else:
    bordered_metric(
        cols[0],
        "Cost with safety factor",
        f"{k_stats['nsc']:.3f}",
        delta=_saving(k_stats["nsc"], naive_stats["nsc"]),
        delta_color="off",
        help="Stock = forecast × safety factor k (k chosen on validation data). "
        "The change is compared with stocking exactly the forecast. " + TOOLTIPS["nsc"],
    )
    rest = cols[1:]
bordered_metric(
    rest[0],
    "Cost at exact forecast",
    f"{naive_stats['nsc']:.3f}",
    delta="baseline",
    delta_color="off",
    help="Cost if we stock exactly the forecast: stock = the forecast itself, with no safety stock. " + TOOLTIPS["nsc"],
)
bordered_metric(
    rest[1],
    "Lost vs leftover units",
    f"{pol_stats['lost_units']:,.0f} lost",
    delta=f"{pol_stats['leftover_units']:,.0f} leftover",
    delta_color="off",
    help=f"Units customers wanted but we did not have, and units left on the shelf, with: {pol_name}.",
)
bordered_metric(
    rest[2],
    "Days fully stocked",
    f"{pol_stats['coverage'] * 100:.1f}%",
    delta=f"target {tau_val * 100:.0f}%",
    delta_color="off",
    help=f"Share of days when the stock covered all demand, with: {pol_name}. " + TOOLTIPS["coverage"],
)

if use_saved:
    st.info(
        f"At 9:1 a lost sale costs nine times a leftover unit, so the planner stocks with a **{QUANT_NAME.lower()}**: "
        "a forecast set high enough to cover demand on about 90% of days.\n\n"
        "The quantile model was fixed as the 9:1 policy before testing; the safety-factor result is shown for "
        "comparison and can be lower."
    )
    with st.expander("Details", expanded=False):
        pol_9 = scores[(scores["model"] == "policy") & (scores["ratio"] == "9:1")]
        xgb_b9 = scores[(scores["model"] == "xgb") & (scores["method"] == "B") & (scores["ratio"] == "9:1")]
        lines = [
            "- Quantile model: `xgbq90` (XGBoost trained on the 0.9 quantile loss); stock column `q_9to1` in "
            "`policy_test_preds.parquet` (method C in the report).",
            f"- Safety factor: `q = k · yhat` with k = {k_val:.2f} from `k_table.csv` (method B).",
        ]
        if not pol_9.empty and not xgb_b9.empty:
            lines.append(
                f"- Report test NSC over all series (`test_scores.csv`): {float(pol_9['NSC'].iloc[0]):.3f} for `q_9to1`, "
                f"{float(xgb_b9['NSC'].iloc[0]):.3f} for `q = k · yhat`."
            )
        st.markdown("\n".join(lines))

st.plotly_chart(
    policy_units_bar_chart(
        naive_stats["lost_units"],
        naive_stats["leftover_units"],
        pol_stats["lost_units"],
        pol_stats["leftover_units"],
        "Lost sales and leftover stock",
        policy_label="Quantile model" if use_saved else "With safety factor",
    ),
    width="stretch", theme=None)

with st.expander("How k was chosen", expanded=False):
    if curves is not None and not curves.empty:
        nearest_ratio = min(
            k_table[k_table["model"] == "xgb"].itertuples(),
            key=lambda r: abs(r.tau - tau_val),
        ).ratio
        st.caption(
            "On validation data, each k from the scan was tried and the cost (NSC) measured; the planner uses "
            "the k with the lowest cost. The test window was never used."
        )
        st.plotly_chart(
            k_curve_chart(curves, nearest_ratio, k_val, f"Validation cost by k at {nearest_ratio}"),
            width="stretch", theme=None)
    else:
        st.info("The validation cost curves (`k_curves.csv`) are not available.")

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
