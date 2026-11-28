# Column audit: Favorita (favorita_stores_1D)

Rule (problem statement §5): a prediction for day t may only use information
available at the end of day t − 14. Ambiguous columns are treated as outcome-like
unless justified below.

## Raw columns

| Column | Type | Reason |
|---|---|---|
| series_id | static | Store × family ID; never changes. ID only, not a model input. |
| date | known-in-advance | Calendar date is always known. Used to derive calendar features, not as a raw input. |
| y (sales) | outcome-like | The target; known only after day t ends. Used only through lags/rolling windows ending at t − 14. |
| onpromotion | known-in-advance (assumption) | Promotions are planned ahead; the problem statement lists planned promotions as known-in-advance. Assumption stated; can be checked by ablation. Missing (NaN) before 2014-04-01, when promotions start being recorded. |
| oil_price | outcome-like | Daily market price, not known 14 days ahead (weekends forward-filled from Friday; forward fill uses only the past, so no leak). Not used: EDA showed only a trend-driven correlation. |
| holiday | known-in-advance | Public holidays are fixed on the calendar in advance. Caveat: 2017-01-01 has no holiday name in the data; Dec 25 / Jan 1 are handled by the `valid` rule instead. Used as `is_holiday`. |
| store_nbr | static | Fixed store ID; a label, not a quantity. Model input, stored as a category. |
| family | static | Product category of the series; never changes. Model input, stored as a category. |
| city | static | Store location; fixed. Model input, stored as a category. |
| state | static | Store location; fixed. Not used (largely duplicates city). |
| type | static | Store format (A–E); fixed. Model input, stored as a category. |
| cluster | static | Fixed grouping of similar stores; a label, not a quantity. Model input, stored as a category. |

## Row selectors (never model inputs)

| Column | Role | Reason |
|---|---|---|
| split | chooses train / val / test rows by date | Bookkeeping, not information about demand. |
| valid | marks fake zeros (store closed, not open yet, family not recorded, Dec 25 / Jan 1) | Rule 2 uses day-t store sales, so as an input it would leak. Used only to choose which rows are trained on and scored. |

## Derived features (v1)

All sales-based features use data at or before t − 14. A value that would come from a fake-zero (invalid) day is set to missing (NaN), never 0.

| Feature | Type | Reason |
|---|---|---|
| lag_14, lag_21, lag_28, lag_35 | outcome-like, lagged | Sales 14/21/28/35 days earlier (same weekday as t). |
| lag_364 | outcome-like, lagged | Sales on the same weekday one year earlier (yearly pattern). |
| roll_mean_14_28, roll_std_14_28 | outcome-like, lagged | Mean and spread of sales over days t − 28 … t − 14. |
| roll_mean_14_90 | outcome-like, lagged | Mean of sales over days t − 90 … t − 14 (longer-term level). |
| days_since_last_sale | outcome-like, lagged | Days since the last real sale, as of t − 14 (detects pauses/restarts). |
| last_active_level | outcome-like, lagged | Mean of the last 4 non-zero sales days, as of t − 14 (level to restart at). |
| store_lag_14 | outcome-like, lagged | The store's total real sales on t − 14. |
| cityfam_lag_14 | outcome-like, lagged | The family's total real sales across the city's stores on t − 14. |
| dow, month, day_of_month | known-in-advance | Calendar of day t. |
| is_holiday | known-in-advance | Holiday on day t (from `holiday`). |
| onpromotion | known-in-advance (assumption) | See raw columns. |
| store_nbr, family, type, cluster, city | static | Categories (see raw columns). |
