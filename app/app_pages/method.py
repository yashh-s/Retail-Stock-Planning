"""Method and rules: 14-day forecasting rule, splits, metrics, column audit, and limitations."""
from __future__ import annotations

import streamlit as st

from app.core.data import format_date, headline_series_ids, load_k_table, load_manifest, load_split_summary
from pipeline import paths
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

split = load_split_summary(ds)
manifest = load_manifest(ds)
if split:
    st.subheader("Chronological splits")
    s1, s2, s3 = st.columns(3)
    bordered_metric(s1, "Train", format_date(split["train_start"]), delta=f"to {format_date(split['train_end'])}", delta_color="off")
    bordered_metric(s2, "Validation", format_date(split["val_start"]), delta=f"to {format_date(split['val_end'])} ({split['n_val']}d)", delta_color="off")
    bordered_metric(s3, "Test (used once)", format_date(split["test_start"]), delta=f"to {format_date(split['test_end'])} ({split['n_test']}d)", delta_color="off")
    scored = set(headline_series_ids(ds))
    st.caption(f"Series scored: **{len(scored):,}**")
    # Mention series dropped before modelling only if they really have no headline rows
    dropped = [s for s in split.get("excluded_series", []) or [] if str(s) not in scored]
    if dropped:
        st.caption(f"{len(dropped)} series were dropped before modelling.")

st.subheader("Evaluation formulas")
st.latex(r"\text{WAPE} = \frac{\sum |y - \hat{y}|}{\sum y}")
st.latex(r"\text{NSC} = \frac{c_u \sum \max(y - q, 0) + c_o \sum \max(q - y, 0)}{\sum y}")

FAVORITA_AUDIT = [
    {"Column / Group": "lag_14, lag_21, lag_28, lag_35, lag_364", "Type": "Outcome-like, lagged", "Rule": "Sales at or before t - 14 (invalid days -> NaN)"},
    {"Column / Group": "roll_mean_14_28, roll_std_14_28, roll_mean_14_90", "Type": "Outcome-like, lagged", "Rule": "Rolling stats ending at t - 14"},
    {"Column / Group": "days_since_last_sale, last_active_level", "Type": "Outcome-like, lagged", "Rule": "Restart memory as of t - 14"},
    {"Column / Group": "store_lag_14, cityfam_lag_14", "Type": "Outcome-like, lagged", "Rule": "Store and city-family totals on t - 14"},
    {"Column / Group": "dow, month, day_of_month, is_holiday", "Type": "Known in advance", "Rule": "Calendar and public holidays for day t"},
    {"Column / Group": "onpromotion", "Type": "Known in advance (assumption)", "Rule": "Planned promotions; NaN before 2014-04-01"},
    {"Column / Group": "store_nbr, family, type, cluster, city", "Type": "Static", "Rule": "Fixed store and product labels"},
]

# Used only if pipeline/report/m5_column_audit.md is missing
M5_AUDIT_FALLBACK = [
    {"Column / Group": "lag_14, lag_21, lag_28, lag_35, lag_364", "Type": "Outcome-like, lagged", "Rule": "Sales at or before t - 14 (invalid days -> NaN)"},
    {"Column / Group": "roll_mean_14_28, roll_std_14_28, roll_mean_14_90", "Type": "Outcome-like, lagged", "Rule": "Rolling stats ending at t - 14"},
    {"Column / Group": "days_since_last_sale, last_active_level", "Type": "Outcome-like, lagged", "Rule": "Restart memory as of t - 14"},
    {"Column / Group": "store_lag_14, item_lag_14, deptstore_lag_14", "Type": "Outcome-like, lagged", "Rule": "Store, item and department-in-store totals on t - 14"},
    {"Column / Group": "dow, month, day_of_month", "Type": "Known in advance", "Rule": "Calendar of day t"},
    {"Column / Group": "snap", "Type": "Known in advance", "Rule": "SNAP day in the store's own state"},
    {"Column / Group": "sell_price, price_chg_4w", "Type": "Known in advance (assumption)", "Rule": "Weekly shelf price on day t and its change vs 28 days earlier"},
    {"Column / Group": "event_Cultural, event_National, event_Religious, event_Sporting", "Type": "Known in advance", "Rule": "Event type on day t, as 0/1"},
    {"Column / Group": "store_id, state_id, item_id, dept_id, cat_id", "Type": "Static", "Rule": "Fixed labels, stored as categories"},
]


@st.cache_data(show_spinner=False)
def m5_audit_rows() -> list[dict]:
    """The 'Derived features (v1)' table of pipeline/report/*column_audit*.md for M5, or the fallback list."""
    files = sorted((paths.PIPELINE / "report").glob("m5*column_audit*.md"))
    if not files:
        return M5_AUDIT_FALLBACK
    rows: list[dict] = []
    in_section = False
    for line in files[0].read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            in_section = line.lower().startswith("## derived features")
            continue
        if in_section and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 3 or cells[0] in ("Feature",) or set(cells[0]) <= set("-: "):
                continue
            rows.append({"Column / Group": cells[0].replace("`", ""), "Type": cells[1], "Rule": " | ".join(cells[2:])})
    return rows or M5_AUDIT_FALLBACK


if ds == "m5":
    st.subheader("Column audit (M5 v1)")
    st.dataframe(m5_audit_rows(), width="stretch", hide_index=True)
else:
    st.subheader("Column audit (Favorita v1)")
    st.dataframe(FAVORITA_AUDIT, width="stretch", hide_index=True)

st.subheader("Limitations")
if ds == "m5":
    cost_note = (
        "- **Single cost ratio across all items:** The planner applies one `c_u : c_o` ratio across all departments, "
        "whereas holding and stock-out costs differ by item in practice."
    )
    assoc_note = (
        "- **Association vs causation:** Price what-if sweeps reflect learned historical associations, not causal "
        "price elasticity. `sell_price` is treated as known in advance, which is an assumption."
    )
else:
    cost_note = (
        "- **Single cost ratio across all products:** The planner applies one `c_u : c_o` ratio across all families, "
        "whereas perishable and non-perishable items have different holding costs in practice."
    )
    assoc_note = "- **Association vs causation:** Promotion what-if sweeps reflect learned historical associations, not causal lift."

edge_note = ""
k_tbl = load_k_table(ds)
if not k_tbl.empty and "edge" in k_tbl.columns:
    edge = k_tbl[(k_tbl["model"] == "xgb") & (k_tbl["edge"].astype(str) == "True")]
    if not edge.empty:
        edge_note = (
            "\n- **k at the edge of the scan:** for "
            + ", ".join(f"`{r}`" for r in edge["ratio"])
            + " the best validation k sits at the upper end of the scanned range, so a larger k might fit better."
        )
st.markdown(
    cost_note + "\n"
    "- **Safety multiplier vs quantile models:** The interactive ratio slider interpolates `k(tau)` from `k_table.csv` on the point-forecast XGBoost model. Dedicated quantile models (`xgbq50`, `xgbq75`, `xgbq90`) are reported in `test_scores.csv` at 1:1, 3:1, and 9:1.\n"
    + assoc_note
    + edge_note
)

if manifest:
    with st.expander("Run manifest", expanded=False):
        st.json({"mode": manifest.get("mode"), "timestamp": manifest.get("timestamp"), "git": manifest.get("git"), "versions": manifest.get("versions")})

render_how_to_read("method")
