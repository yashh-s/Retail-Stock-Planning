# Decision log: Favorita v1 features (Handoff 1b)

Running list of decisions made during EDA 4 (`pipeline/notebooks/02_eda_features.ipynb`) and v1 feature building.
Each entry: what we decided, the evidence, and **who has to act on it**.
EDA uses dev data only (train + val, valid rows); the test window is never used for feature choices.

| # | Decision | Evidence | Who acts | What they do |
|---|---|---|---|---|
| 1 | Add `month` and `lag_364` | Every year peaks in December (+15–30% vs Nov) and drops in January; the shape repeats each year | Team B | Nothing (new columns) |
| 2 | Keep `lag_364` even though April 2017 (test) points into the April 2016 earthquake spike | Option (a): keep it, measure the weakness, no hand-made date rule | **Saharsh (Analysis E)** | Compare test WAPE for April 2017 vs other test months; check for over-prediction |
| 3 | Add `day_of_month`; drop `is_payday` | Payday itself only +1% (467 vs 462 units per series-day), but a monthly cycle: peak on day 1, falling to ~day 11, dip on days 25–29 | Team B | Nothing |
| 4 | `onpromotion` = missing (NaN) before promotions start being recorded (first recorded promo: **2014-04-01**, found from the data) | 0% of rows promoted in 2013, then 14% → 52% (2014–2017): a zero before that date means "not recorded", not "no promotion" | **Team B** | XGBoost handles NaN; sklearn models need the fill in `model_input` |
| 5 | Add `onpromotion`; read its importance as association, not cause | Lift ~1–3.5× in almost every family; SCHOOL AND OFFICE SUPPLIES ~20× is mostly back-to-school season | **Akshath (Analysis F)** | See note below |
| 6 | Drop oil (no `oil_lag_14`) | Levels correlate −0.51 with sales, but week-to-week changes only +0.05: the −0.51 comes from two opposite trends (oil falls, sales grow), not from oil moving sales. The sales level is already carried by lags and rolling means | Team B | Nothing. Optional ablation: add `oil_lag_14` back and compare val WAPE |
| 7 | Add static categories `type`, `cluster`, `city` (as categories, like `store_nbr`) | Store type A sells ~920 units per series-day vs ~250 for type C (3.7×); clusters range ~230 → ~1,150 (5×). They group similar stores, so small stores borrow strength from similar ones | Team B | Nothing (use `model_input` for encoding) |
| 8 | **RESOLVED:** `valid` rule 3 extended to partial recording gaps: a family-day is invalid if the family's chain-wide total is < 10% of its normal level (median of its non-zero daily totals, dev data only) for 7+ days in a row. Found by Vishudha in EDA 4; implemented in `split.py` by Yash (Nov 27) | PRODUCE snapped between ~0 and ~100k/day on month boundaries (Mar–Dec 2013, Feb 2014, Apr–Jun 2014, Aug 2014, Jan–May 2015; e.g. Jan–May 2015: 26/51 stores at 0, the rest ~11/day vs ~2,300 normal). Rule 3 invalid rows 293,870 → 326,542; train valid 1,726,896 → 1,703,985; val and test unchanged; seasonal families (SCHOOL AND OFFICE SUPPLIES) not flagged; baselines unchanged | Everyone | `git pull`, then rerun `split.py` → `features.py` (→ `baselines.py`) |

## Note for Akshath (Analysis F): correlation is not causation

The promo lift plot shows that promo days **coincide** with high sales. It cannot prove that promotions **cause** all of that increase:

- **Season:** items are promoted when demand is already high. SCHOOL AND OFFICE SUPPLIES is promoted during back-to-school, so its ~20× lift is mostly the season.
- **Trend:** promotions grow from 14% of rows (2014) to 52% (2017) while sales also grow, so part of the lift is "later years sell more".

This is fine for forecasting: the model also gets `month`, lags and rolling means, so it can separate season and level from promotion.
**But in the report, do not claim "promotions cause +X% sales" from feature importance or partial dependence alone.** Describe it as: "the model relies on `onpromotion`; promo days are associated with higher sales, partly confounded with season and trend."
