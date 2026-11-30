"""What-if simulator: live XGBoost re-forecast on known-in-advance inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.core.charts import price_sweep_chart, promo_sweep_chart
from app.core.data import (
    format_date,
    load_k_table,
    load_series_meta,
    series_features,
    series_label_for_id,
)
from app.core.data import series_preds as get_series_preds
from app.core.glossary import FEATURE_GROUPS
from app.core.model import load_xgb_bundle, predict_xgb
from app.core.stocking import interpolate_k, parse_ratio
from app.core.ui import bordered_metric, check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]
ratio = st.session_state["cost_ratio"]

WHAT_IF_QUESTION = {
    "favorita": "How would the forecast change if this day had a promotion or a holiday?",
    "m5": "How would the forecast change if the price, SNAP status or an event on this day were different?",
}

render_page_header(
    "What-if simulator",
    WHAT_IF_QUESTION.get(ds, WHAT_IF_QUESTION["favorita"]),
    ds,
)


CHECKBOX_LABELS = {
    "snap": "SNAP day",
    "is_holiday": "Holiday",
    "event_National": "National event",
    "event_Religious": "Religious event",
    "event_Cultural": "Cultural event",
    "event_Sporting": "Sporting event",
}


def older_price(price: float, chg_4w: float) -> float:
    """The price 28 days earlier, recovered from the table's price_chg_4w = sell_price(t) / sell_price(t - 28) - 1
    (pipeline/data_prep/features.py, _m5). NaN when it cannot be recovered."""
    if pd.isna(price) or pd.isna(chg_4w) or (1.0 + chg_4w) == 0:
        return float("nan")
    return float(price) / (1.0 + float(chg_4w))


def derived_price_chg(new_price: float, old_price: float, original_chg: float) -> float:
    """price_chg_4w recomputed for an edited sell_price; the original value when there is no older price."""
    if pd.isna(old_price) or old_price == 0:
        return float(original_chg) if pd.notna(original_chg) else float("nan")
    return float(new_price) / old_price - 1.0


if not check_dataset_ready(ds):
    st.stop()

sid = st.session_state.get("series_id")
if not sid:
    st.warning("Select a store and product in the sidebar.")
    st.stop()

meta = load_series_meta(ds)
k_table = load_k_table(ds)
bundle = load_xgb_bundle(ds)

series_feats = series_features(ds, sid)  # cached small copies of this series' rows, sorted by date
series_preds = get_series_preds(ds, sid)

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
decision_date = pd.Timestamp(sel_date) - pd.Timedelta(14, unit="D")
st.caption(f"Decision made at end of **{format_date(decision_date)}** (*t - 14*). Past-sales features are locked.")

row = series_feats[series_feats["date"] == sel_date].iloc[[0]].copy()
orig_yhat_arr = series_preds.loc[series_preds["date"] == sel_date, "yhat"]
orig_yhat = float(orig_yhat_arr.iloc[0]) if not orig_yhat_arr.empty else float(predict_xgb(bundle, row)[0])

known_cols = (
    ["onpromotion", "is_holiday"]
    if ds == "favorita"
    # M5: price_chg_4w is derived from sell_price (below), so it is shown but not editable
    else [c for c in ["snap", "sell_price", "event_Cultural", "event_National", "event_Religious", "event_Sporting"] if c in row.columns]
)
orig_price = float(row["sell_price"].iloc[0]) if "sell_price" in row.columns and pd.notna(row["sell_price"].iloc[0]) else float("nan")
orig_chg = float(row["price_chg_4w"].iloc[0]) if "price_chg_4w" in row.columns and pd.notna(row["price_chg_4w"].iloc[0]) else float("nan")
prev_price = older_price(orig_price, orig_chg)  # the price 28 days before the target day, fixed history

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
                    st.checkbox(CHECKBOX_LABELS.get(col_name, col_name.replace("_", " ").title()), value=bool(int(cur_val) if not pd.isna(cur_val) else 0))
                )
            elif col_name == "sell_price":
                if pd.isna(cur_val):
                    st.caption("sell_price: no price on this day, so it cannot be edited.")
                else:
                    edited_vals[col_name] = st.number_input(
                        "Sell price",
                        min_value=0.01,
                        value=float(cur_val),
                        step=0.05,
                        format="%.2f",
                    )
            else:
                edited_vals[col_name] = st.number_input(
                    col_name,
                    value=float(0.0 if pd.isna(cur_val) else cur_val),
                    step=0.05,
                )
    submitted = st.form_submit_button("Re-forecast", type="primary")

edited_row = row.copy()
for k_col, v_val in edited_vals.items():
    edited_row[k_col] = v_val
if "sell_price" in edited_vals and "price_chg_4w" in edited_row.columns:
    # price_chg_4w follows the edited price (the older price is history and does not change)
    new_chg = derived_price_chg(edited_vals["sell_price"], prev_price, orig_chg)
    edited_row["price_chg_4w"] = new_chg
    shown = "n/a" if pd.isna(new_chg) else f"{new_chg * 100:+.1f}%"
    was = "n/a" if pd.isna(orig_chg) else f"{orig_chg * 100:+.1f}%"
    st.caption(
        f"`price_chg_4w` (derived from sell_price, not editable): **{shown}** "
        f"(original {was}; price 28 days earlier {'n/a' if pd.isna(prev_price) else f'{prev_price:,.2f}'})."
    )

with st.spinner("Running live XGBoost prediction..."):
    new_yhat = float(predict_xgb(bundle, edited_row)[0])

diff_units = new_yhat - orig_yhat
diff_pct = (diff_units / orig_yhat * 100.0) if orig_yhat > 0 else 0.0
new_q = k_val * new_yhat

m1, m2, m3, m4 = st.columns(4)
bordered_metric(m1, "Original forecast (yhat)", f"{orig_yhat:,.1f}")
bordered_metric(m2, "New forecast (yhat)", f"{new_yhat:,.1f}", delta=f"{diff_units:+,.1f} units")
bordered_metric(m3, "Change (%)", f"{diff_pct:+.1f}%")
bordered_metric(m4, f"New stock q ({ratio}, k={k_val:.2f})", f"{new_q:,.1f}")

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
        width="stretch", theme=None)
    st.caption(
        "Note: This curve shows the model's learned response, not a proven causal effect "
        "(in historical data, promotions coincide with high-demand seasons)."
    )

if "sell_price" in edited_vals and pd.notna(orig_price) and "price_chg_4w" in row.columns:
    multiples = np.linspace(0.5, 1.5, 21)
    price_grid = orig_price * multiples
    sweep_rows = pd.concat([edited_row] * len(price_grid), ignore_index=True)
    sweep_rows["sell_price"] = price_grid
    sweep_rows["price_chg_4w"] = [derived_price_chg(p_, prev_price, orig_chg) for p_ in price_grid]
    with st.spinner("Computing price sweep..."):
        price_yhat = predict_xgb(bundle, sweep_rows)
    price_df = pd.DataFrame({"price": price_grid, "multiple": multiples, "yhat": price_yhat})
    st.plotly_chart(
        price_sweep_chart(
            price_df,
            float(edited_vals["sell_price"]),
            f"{series_label_for_id(meta, sid, ds)}: model response across sell prices (0.5x to 1.5x of the day's price)",
        ),
        width="stretch", theme=None)
    st.caption(
        "Note: This curve shows the model's learned response, not a proven causal effect "
        "(in historical data, price cuts coincide with other demand drivers)."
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
        st.dataframe(locked_df, width="stretch", hide_index=True)

render_how_to_read("what_if")
