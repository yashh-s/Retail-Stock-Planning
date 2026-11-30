"""Method and rules: 14-day forecasting rule, splits, metrics, column audit, and limitations."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core.data import (
    format_date,
    headline_preds,
    headline_series_ids,
    load_k_table,
    load_manifest,
    load_split_summary,
)
from app.core.model import load_xgb_bundle
from app.core.stocking import SLIDER_RATIOS
from pipeline.data_prep import config as data_config
from pipeline.data_prep import features as F
from app.core.ui import bordered_metric, render_how_to_read, render_page_header

ds = st.session_state["dataset"]

render_page_header(
    "Method and rules",
    "How was this built, and why can the numbers be trusted?",
    ds,
    ignores_series=True,
)

st.subheader("The 14-day decision rule")
RULE_TEXT = {
    "favorita": {
        "cutoff": "All sales-based features (lags, rolling means, store and city-family aggregates) stop at `t - 14`. Fake zeros (`valid == False`) are treated as missing, never 0.",
        "known": "Only calendar features (`dow`, `month`, `day_of_month`), holidays (`is_holiday`) and planned promotions (`onpromotion`) are read for day `t`.",
    },
    "m5": {
        "cutoff": "All sales-based features (lags, rolling means, store, item and department aggregates) stop at `t - 14`. Fake zeros (`valid == False`) are treated as missing, never 0.",
        "known": "Only calendar features (`dow`, `month`, `day_of_month`), `sell_price` (and `price_chg_4w`), SNAP days (`snap`) and events (`event_*`) are read for day `t`. Prices are set ahead like a promotion; this is an assumption, checked in the ablation.",
    },
}
rt = RULE_TEXT.get(ds, RULE_TEXT["favorita"])
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.markdown("**1. Cutoff: end of day `t - 14`**")
        st.caption(rt["cutoff"])
with c2:
    with st.container(border=True):
        st.markdown("**2. Known in advance**")
        st.caption(rt["known"])
with c3:
    with st.container(border=True):
        st.markdown("**3. Target day `t`**")
        st.caption("The model predicts `yhat`, and the stocking rule sets `q = k * yhat` using `k` fixed on validation data.")

split = load_split_summary(ds)  # copy of pipeline/datasets/<ds>/results/<ds>_split_summary.json
manifest = load_manifest(ds)
if split:
    st.subheader("Chronological splits")
    s1, s2, s3 = st.columns(3)
    bordered_metric(s1, "Train", format_date(split["train_start"]), delta=f"to {format_date(split['train_end'])}", delta_color="off")
    bordered_metric(s2, "Validation", format_date(split["val_start"]), delta=f"to {format_date(split['val_end'])} ({split['n_val']}d)", delta_color="off")
    bordered_metric(s3, "Test (used once)", format_date(split["test_start"]), delta=f"to {format_date(split['test_end'])} ({split['n_test']}d)", delta_color="off")

    # Timeline and test window, all from the split summary (pipeline/data_prep/split.py: n_test = round(0.10 * T))
    T, n_test = int(split["T"]), int(split["n_test"])
    raw_name = data_config.get(ds)["raw"]  # e.g. m5_1D, favorita_stores_1D
    freq = raw_name.rsplit("_", 1)[-1]
    freq_word = {"1D": "daily"}.get(freq, freq)
    st.markdown(
        f"Timeline D = **{T:,} days**; test window = last 10% (n_test = round(0.10 × D) = **{n_test} days**), "
        f"test start **{format_date(split['test_start'])}**; data config: {freq_word} ({freq})."
    )
    if round(0.10 * T) != n_test:
        st.warning(f"round(0.10 × {T}) = {round(0.10 * T)}, but the split summary says n_test = {n_test}.")

    # Exclusion report: A, B from the split summary; C = series actually scored (at least one headline test row)
    n_all = int(split.get("n_series", 0))
    excluded = [str(x) for x in (split.get("excluded_series") or [])]
    n_excl = int(split.get("n_series_excluded", len(excluded)))
    scored = set(headline_series_ids(ds))
    st.markdown(
        f"Series in dataset: **{n_all:,}**; excluded (no valid development observation): **{n_excl:,}**; "
        f"scored: **{len(scored):,}**."
    )
    if n_all - n_excl != len(scored):
        hp = headline_preds(ds)
        excl_rows = int(hp["series_id"].isin(set(excluded)).sum())
        excl_scored = len(set(excluded) & scored)
        total_rows = len(hp)
        st.warning(
            f"{excl_scored} series had no valid development observation but still have test rows "
            f"({excl_rows:,} of {total_rows:,}, {excl_rows / total_rows * 100:.2f}%); they are kept in the scored "
            "set, so all numbers shown include them."
        )

st.subheader("Evaluation formulas")
st.latex(r"\text{WAPE} = \frac{\sum |y - \hat{y}|}{\sum y}")
st.latex(r"\text{NSC} = \frac{c_u \sum \max(y - q, 0) + c_o \sum \max(q - y, 0)}{\sum y}")

# Column audit: one row per model input. Types follow the problem statement; each justification is taken
# from the feature code (pipeline/data_prep/features.py) and the column audits in pipeline/report/.
_OUT = "outcome-like"
_KNOWN = "known-in-advance"
_STATIC = "static"
AUDIT = {
    "lag_14": (_OUT, "Sales 14 days earlier; only real sales are used (fake zeros become missing)."),
    "lag_21": (_OUT, "Sales 21 days earlier; at or before t - 14."),
    "lag_28": (_OUT, "Sales 28 days earlier; at or before t - 14."),
    "lag_35": (_OUT, "Sales 35 days earlier; at or before t - 14."),
    "lag_364": (_OUT, "Sales on the same weekday one year earlier; at or before t - 14."),
    "roll_mean_14_28": (_OUT, "Mean of sales over days t - 28 to t - 14."),
    "roll_std_14_28": (_OUT, "Spread of sales over days t - 28 to t - 14."),
    "roll_mean_14_90": (_OUT, "Mean of sales over days t - 90 to t - 14."),
    "days_since_last_sale": (_OUT, "Days since the last real sale, measured as of t - 14."),
    "last_active_level": (_OUT, "Mean of the last 4 selling days, measured as of t - 14."),
    "store_lag_14": (_OUT, "The store's total real sales on t - 14."),
    "cityfam_lag_14": (_OUT, "This product family's total real sales across the city on t - 14."),
    "item_lag_14": (_OUT, "This item's total real sales across all stores on t - 14."),
    "deptstore_lag_14": (_OUT, "This department's total real sales within the store on t - 14."),
    "dow": (_KNOWN, "Day of week of day t; the calendar is always known."),
    "month": (_KNOWN, "Month of day t; the calendar is always known."),
    "day_of_month": (_KNOWN, "Day of month of day t; the calendar is always known."),
    "is_holiday": (_KNOWN, "Holiday flag for day t from the published holiday calendar."),
    "onpromotion": (_KNOWN, "Assumption: promotions are planned ahead; missing before promotions were first recorded."),
    "snap": (_KNOWN, "SNAP payout days follow a fixed state calendar; uses the store's own state."),
    "sell_price": (_KNOWN, "Assumption: the weekly shelf price is set ahead, like a planned promotion (checked in the ablation)."),
    "price_chg_4w": (_KNOWN, "Assumption: day t's price over the price 28 days earlier, minus 1 (same price assumption)."),
    "event_Cultural": (_KNOWN, "Dated cultural events are known ahead."),
    "event_National": (_KNOWN, "Dated national events are known ahead."),
    "event_Religious": (_KNOWN, "Dated religious events are known ahead."),
    "event_Sporting": (_KNOWN, "Dated sporting events (e.g. the Super Bowl) are known ahead."),
    "store_nbr": (_STATIC, "Store label; never changes."),
    "family": (_STATIC, "Product family label; never changes."),
    "type": (_STATIC, "Store type from the store list; fixed."),
    "cluster": (_STATIC, "Store cluster from the store list; fixed."),
    "city": (_STATIC, "The store's city; fixed."),
    "store_id": (_STATIC, "Store label; never changes."),
    "state_id": (_STATIC, "The store's state; fixed."),
    "item_id": (_STATIC, "Product label; never changes."),
    "dept_id": (_STATIC, "Product department; fixed."),
    "cat_id": (_STATIC, "Product category; fixed."),
}


def audit_table(inputs: list[str]) -> pd.DataFrame:
    """One row per model input, in the model's input order."""
    return pd.DataFrame(
        [{"Input column": c, "Type": AUDIT[c][0], "Justification": AUDIT[c][1]} for c in inputs if c in AUDIT]
    )


bundle = load_xgb_bundle(ds)
inputs = list(bundle["features"]) if bundle else list(F.V1.get(ds, []))
st.subheader(f"Column audit ({'M5' if ds == 'm5' else 'Favorita'} v1)")
with st.expander("Every model input, its type, and why it is allowed under the 14-day rule", expanded=True):
    audit_df = audit_table(inputs)
    if audit_df.empty:
        st.warning("The column audit is empty: no model inputs were found.")
    else:
        st.dataframe(audit_df, width="stretch", hide_index=True)
        st.caption(f"{len(audit_df)} model inputs.")
    missing = [c for c in inputs if c not in AUDIT]
    if missing:
        st.warning("No audit entry for: " + ", ".join(missing))

st.subheader("Limitations")
if ds == "m5":
    cost_note = (
        "- **One cost ratio for every item:** the planner uses the same lost-sale to leftover cost ratio for all "
        "departments, although these costs differ by item in practice."
    )
    assoc_note = (
        "- **Association, not cause:** the price what-if curve shows what the model learned from past data, not "
        "how customers would really react to a price change. The price on the forecast day is treated as known in "
        "advance, which is an assumption."
    )
else:
    cost_note = (
        "- **One cost ratio for every product:** the planner uses the same lost-sale to leftover cost ratio for all "
        "families, although perishable and non-perishable items have different holding costs in practice."
    )
    assoc_note = (
        "- **Association, not cause:** the promotion what-if curve shows what the model learned from past data, "
        "not the true effect of a promotion (promotions often fall in busy seasons)."
    )

edge_note = ""
k_tbl = load_k_table(ds)
if not k_tbl.empty and "edge" in k_tbl.columns:
    edge = k_tbl[(k_tbl["model"] == "xgb") & (k_tbl["edge"].astype(str) == "True")]
    if not edge.empty:
        edge_note = (
            "\n- **Safety factor at the end of its range:** at "
            + ", ".join(
                str(r) if str(r) in SLIDER_RATIOS else f"{r} (reachable only through custom cost weights)"
                for r in edge["ratio"]
            )
            + " the best safety factor found on validation was the largest one tried, so a larger one might do better."
        )
st.markdown(
    cost_note + "\n"
    "- **Safety factor or quantile model:** at 1:1 and 3:1 the stock is the forecast times a safety factor chosen "
    "on validation data; at 9:1 it is a separate quantile model that forecasts a high (90th-percentile) demand. "
    "Separate quantile models were also scored for 1:1 and 3:1 in the report, but the app does not use them.\n"
    + assoc_note
    + edge_note
)

if manifest:
    with st.expander("Run manifest", expanded=False):
        st.json({"mode": manifest.get("mode"), "timestamp": manifest.get("timestamp"), "git": manifest.get("git"), "versions": manifest.get("versions")})

render_how_to_read("method")
