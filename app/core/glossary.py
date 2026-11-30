"""Tooltips, feature-group labels, and 'How to read this' help text."""

FEATURE_GROUPS = {
    "lag_14": "Recent sales",
    "lag_21": "Recent sales",
    "lag_28": "Recent sales",
    "lag_35": "Recent sales",
    "roll_mean_14_28": "Recent sales",
    "roll_std_14_28": "Recent sales",
    "roll_mean_14_90": "Long memory",
    "lag_364": "Long memory",
    "days_since_last_sale": "Long memory",
    "last_active_level": "Long memory",
    "dow": "Calendar",
    "month": "Calendar",
    "day_of_month": "Calendar",
    "onpromotion": "Promotion & holiday",
    "is_holiday": "Promotion & holiday",
    "snap": "Promotion & holiday",
    "sell_price": "Promotion & holiday",
    "price_chg_4w": "Promotion & holiday",
    "event_Cultural": "Promotion & holiday",
    "event_National": "Promotion & holiday",
    "event_Religious": "Promotion & holiday",
    "event_Sporting": "Promotion & holiday",
    "store_lag_14": "Store aggregates",
    "cityfam_lag_14": "Store aggregates",
    "item_lag_14": "Store aggregates",
    "deptstore_lag_14": "Store aggregates",
    "store_nbr": "Static",
    "family": "Static",
    "type": "Static",
    "cluster": "Static",
    "city": "Static",
    "store_id": "Static",
    "state_id": "Static",
    "item_id": "Static",
    "dept_id": "Static",
    "cat_id": "Static",
}

# Readable feature names. Each meaning is taken from pipeline/data_prep/features.py (build_features_v1,
# group_lag, _favorita, _m5); t is the forecast day, and sales features stop at t - 14.
FEATURE_LABELS = {
    "lag_14": "Sales 14 days earlier",
    "lag_21": "Sales 21 days earlier",
    "lag_28": "Sales 28 days earlier",
    "lag_35": "Sales 35 days earlier",
    "lag_364": "Sales one year earlier (same weekday)",
    "roll_mean_14_28": "Average sales, days t-28 to t-14",
    "roll_std_14_28": "Sales variability, days t-28 to t-14",
    "roll_mean_14_90": "Average sales, days t-90 to t-14",
    "days_since_last_sale": "Days since the last sale (as of t-14)",
    "last_active_level": "Average of the last 4 selling days (as of t-14)",
    "dow": "Day of week",
    "month": "Month",
    "day_of_month": "Day of month",
    "onpromotion": "Items on promotion",
    "is_holiday": "Holiday",
    "snap": "SNAP day",
    "sell_price": "Price",
    "price_chg_4w": "Price change vs 4 weeks earlier",
    "event_Cultural": "Cultural event",
    "event_National": "National event",
    "event_Religious": "Religious event",
    "event_Sporting": "Sporting event",
    "store_lag_14": "Whole-store sales 14 days earlier",
    "cityfam_lag_14": "This family's sales across the city, 14 days earlier",
    "item_lag_14": "This item's sales across all stores, 14 days earlier",
    "deptstore_lag_14": "This department's sales in the store, 14 days earlier",
    "store_nbr": "Store",
    "family": "Product family",
    "type": "Store type",
    "cluster": "Store cluster",
    "city": "City",
    "store_id": "Store",
    "state_id": "State",
    "item_id": "Item",
    "dept_id": "Department",
    "cat_id": "Category",
}


def feature_label(name: str) -> str:
    """Readable name of a model feature (the raw name if it has no label)."""
    return FEATURE_LABELS.get(str(name), str(name))


GROUP_COLORS = {
    "Recent sales": "#2563EB",
    "Long memory": "#7C3AED",
    "Calendar": "#0D9488",
    "Promotion & holiday": "#F59E0B",
    "Store aggregates": "#4B5563",
    "Static": "#9CA3AF",
}

TOOLTIPS = {
    "wape": (
        "Weighted Absolute Percentage Error: sum(|y - yhat|) / sum(y). "
        "Measures total unit error relative to total units sold. Lower is better."
    ),
    "nsc": (
        "Normalized Stocking Cost: (c_u * sum(max(y - q, 0)) + c_o * sum(max(q - y, 0))) / sum(y). "
        "Combines lost-sale penalty and leftover-stock penalty per unit sold. Lower is better."
    ),
    "cost_ratio": (
        "Assumed cost of 1 lost sale (c_u) relative to 1 leftover unit (c_o). "
        "Higher ratios mean stockouts hurt more, so optimal stock q rises above the forecast."
    ),
    "tau": "Target service level tau = c_u / (c_u + c_o): the share of days demand should be covered.",
    "k": (
        "Safety multiplier k chosen on validation data (never tuned on test): "
        "stock quantity q = k * yhat."
    ),
    "coverage": "Share of days where stocked quantity q met or exceeded actual sales y (y <= q).",
    "bias": (
        "Ratio of total forecasted units to total actual units (sum(yhat) / sum(y)). "
        "Above 1.00 means over-forecasting; below 1.00 means under-forecasting."
    ),
    "mae": "Mean Absolute Error: average miss in units per series-day.",
    "rmse": "Root Mean Squared Error: penalizes large single-day misses more heavily than MAE.",
}

HOW_TO_READ = {
    "home": (
        "This overview summarizes the final test-window evaluation. "
        "All forecasts for day *t* were produced using only information available at the end of day *t - 14*. "
        "WAPE measures forecast accuracy on `yhat`; Normalized Stocking Cost (NSC) measures the cost of the "
        "stocking decision `q` at the selected lost-sale vs leftover cost ratio."
    ),
    "explorer": (
        "The dark line is actual sales (*y*), the blue line is the model's forecast (*yhat*), and the orange "
        "step line is the recommended stock (*q* = *k* * *yhat* for the selected cost ratio). "
        "Hover any date to see its decision date (*t - 14*). Favorita: promotion days are marked as dots and holidays as shaded bands. M5: SNAP days are diamonds and event days are shaded bands."
    ),
    "planner": (
        "Stocking the raw forecast (*q* = *yhat*) treats a lost sale and a leftover unit equally. "
        "When a lost sale costs more (*c_u > c_o*), multiplying by the validation-tuned safety factor *k* "
        "reduces total stocking cost (NSC). The cost curve comes strictly from validation data; test data was never used to choose *k*."
    ),
    "what_if": (
        "Only inputs known in advance can be edited: promotion count and holiday flag for Favorita; sell price, SNAP day and event flags for M5. "
        "In M5 `price_chg_4w` is recomputed from the edited price (against the price 28 days earlier) and cannot be edited on its own. "
        "Past-sales features (lags and rolling means up to *t - 14*) are locked because they are fixed on the decision date. "
        "Note: the promotion (Favorita) or price (M5) sweep shows the model's learned association, not a proven causal lift (promotions often coincide with peak seasons)."
    ),
    "explain": (
        "The waterfall chart uses XGBoost's exact tree contributions (`pred_contribs=True`) to decompose a single "
        "forecast from the model's average baseline prediction up to the final *yhat*. "
        "The whole-model view shows global feature importance grouped by feature family."
    ),
    "errors": (
        "Groups are sorted by WAPE (highest error first) against the overall test WAPE dashed line. "
        "Bias shows whether the model over-forecasts (> 1.00) or under-forecasts (< 1.00). "
        "Headline numbers use the same rows as the test scores; restart rows (valid rows without lag_14) are shown separately. "
        "Click a heatmap cell to open that store and product group in the Forecast explorer. "
        "In Favorita, April 2017 stands out because `lag_364` points back to the April 2016 earthquake demand spike."
    ),
    "ablation": (
        "Validation WAPE as feature groups are added one after another (cumulative steps), plus checks that remove or "
        "swap one input from the full set, and the PCA compression experiments from the benchmark. "
        "Compare each step with the one before it; the key takeaways below are specific to the selected dataset."
    ),
    "leaderboard": (
        "Every model and baseline was tuned on validation data only and evaluated once on the held-out test window. "
        "The scatter plot compares test WAPE against training fit time to show the accuracy-compute trade-off."
    ),
    "method": (
        "Documents the 14-day forecasting rule, chronological train/validation/test splits, evaluation formulas, "
        "column audit, and known limitations."
    ),
}
