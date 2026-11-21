# Column audit: Favorita (favorita_stores_1D)

Rule (problem statement §5): a prediction for day t may only use information
available at the end of day t − 14. Ambiguous columns are treated as outcome-like
unless justified below.

| Column | Type | Reason |
|---|---|---|
| series_id | static | Store × family ID; never changes. ID only, not a model input. |
| date | known-in-advance | Calendar date is always known. Used to derive calendar features, not as a raw input. |
| y (sales) | outcome-like | The target; known only after day t ends. Used only as lags ≥ 14 days. |
| onpromotion | known-in-advance (assumption) | Promotions are planned ahead; the problem statement lists planned promotions as known-in-advance. Assumption stated; can be checked by ablation. |
| oil_price | outcome-like | Daily market price, not known 14 days ahead. Used only as oil_lag_14. |
| holiday | known-in-advance | Public holidays are fixed on the calendar in advance. |
| store_nbr | static | Fixed store ID; a label, not a quantity (to be encoded as a category). |
| family | static | Product category of the series; never changes. |
| city | static | Store location; fixed. |
| state | static | Store location; fixed. |
| type | static | Store format (A–E); fixed. |
| cluster | static | Fixed grouping of similar stores; a label, not a quantity. |

## Derived features
| Feature | Type | Reason |
|---|---|---|
| lag_14 | outcome-like, lagged | Sales on t − 14, the last day known at decision time. |
| dow | known-in-advance | Day of week of day t (calendar). |