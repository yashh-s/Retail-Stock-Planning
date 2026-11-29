# Column audit: M5 (m5_1D, subset of 300 items x 10 stores)

Rule (problem statement §5): a prediction for day t may only use information
available at the end of day t − 14. Ambiguous columns are treated as outcome-like
unless justified below.

## Raw columns

| Column | Type | Reason |
|---|---|---|
| series_id (`id`) | static | Item × store ID, e.g. FOODS_1_001_CA_1; never changes. ID only, not a model input. |
| date (`timestamp`) | known-in-advance | Calendar date is always known. Used to derive calendar features, not as a raw input. |
| y (`target`) | outcome-like | Units sold on day t; the target. Known only after day t ends. Used only through lags/rolling windows ending at t − 14. |
| sell_price | known-in-advance (assumption) | Weekly shelf price: in our subset all 8,049 changes fall on a Saturday (Walmart's week start); median ~485 days between changes. Walmart sets its own prices ahead, like a planned promotion, so we treat day t's price as known. Caveat: M5 describes it as the week's average price, so it may carry a little information from later in the same week. Checked by ablation: swap in `price_lag_14` (price as of t − 14, always allowed) and compare val WAPE. |
| snap_CA, snap_TX, snap_WI | known-in-advance | Food-stamp (SNAP) payout days follow a fixed state calendar: 10 days a month (CA days 1–10; TX and WI on fixed spread-out days up to the 15th). Each store uses only its own state's column, combined into one `snap` feature. |
| event_Cultural, event_National, event_Religious, event_Sporting | known-in-advance | Dated events (e.g. Super Bowl, Easter, Thanksgiving); the same for every series on a date. |
| item_id | static | The product (300 in the subset); never changes. Model input, stored as a category. |
| dept_id | static | Product department (7); fixed. Model input, stored as a category. |
| cat_id | static | Product category (FOODS, HOBBIES, HOUSEHOLD); fixed. Model input, stored as a category. |
| store_id | static | Store (10); a label, not a quantity. Model input, stored as a category. |
| state_id | static | Store's state (CA, TX, WI); fixed. Model input, stored as a category. |

## Row selectors (never model inputs)

| Column | Role | Reason |
|---|---|---|
| split | chooses train / val / test rows by date | Bookkeeping, not information about demand. |
| valid | marks fake zeros: Dec 25 (rule 0), store sold nothing that day (rule 2, e.g. WI_1 on 2011-02-02), item at < 10% of its normal level in all stores for 7+ days (rule 3) | Rules 2 and 3 use day-t sales totals, so as an input it would leak. Used only to choose which rows are trained on and scored. |

## Derived features (v1)

Table: `pipeline/datasets/m5/features/m5_features_v1.parquet`, 4,781,782 rows (every row kept; fake-zero inputs are NaN, never 0).
Model inputs: `features.FEATURES_V1_M5` (28 columns); the table holds exactly these plus `series_id, date, split, valid, y`. All sales-based features use data at or before t − 14 (checked: every lag equals the real sales on date − k, looked up by date).

| Feature | Type | Reason |
|---|---|---|
| lag_14, lag_21, lag_28, lag_35 | outcome-like, lagged | Sales 14/21/28/35 days earlier (same weekday as t). |
| lag_364 | outcome-like, lagged | Same weekday one year earlier (yearly pattern, Dec dips). Missing for the first year of each series (29% of rows). |
| roll_mean_14_28, roll_std_14_28 | outcome-like, lagged | Mean and spread of sales over days t − 28 … t − 14. |
| roll_mean_14_90 | outcome-like, lagged | Mean over days t − 90 … t − 14 (longer-term level). |
| days_since_last_sale | outcome-like, lagged | Days since the last real sale, as of t − 14; 70% of M5 series are intermittent, so pauses are normal. |
| last_active_level | outcome-like, lagged | Mean of the last 4 non-zero sales days, as of t − 14 (level to restart at). |
| store_lag_14 | outcome-like, lagged | The store's total real sales (our 300 items) on t − 14. |
| item_lag_14 | outcome-like, lagged | The item's total real sales across all 10 stores on t − 14 (chain-wide demand and gaps, e.g. FOODS_3_090). |
| deptstore_lag_14 | outcome-like, lagged | The department's total within the store on t − 14 (M5's version of Favorita's city × family). |
| dow, month, day_of_month | known-in-advance | Calendar of day t. |
| snap | known-in-advance | SNAP day in this store's own state (from snap_CA / TX / WI). |
| sell_price | known-in-advance (assumption) | See raw columns. |
| price_chg_4w | known-in-advance (assumption) | sell_price on t ÷ sell_price on t − 28, minus 1 (a cut shows as negative). |
| event_Cultural, event_National, event_Religious, event_Sporting | known-in-advance | Event type on day t, as 0/1. |
| store_id, state_id, item_id, dept_id, cat_id | static | Categories (see raw columns). |

Ablation only: `price_lag_14` (price as of t − 14, always allowed) is NOT in the table, because the benchmark treats every table column as an input. The price ablation computes it in one line (`groupby("series_id")["sell_price"].shift(14)`) and swaps it in for `sell_price` + `price_chg_4w`, to measure what the price assumption is worth.
