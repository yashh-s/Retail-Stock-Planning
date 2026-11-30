"""Feature ablation (Analysis A): which feature groups and PCA compressions matter."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.core.charts import COLOR_FORECAST, COLOR_STOCK, _apply_layout
from app.core.data import load_ablation, load_results
from app.core.ui import check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]

render_page_header(
    "Feature ablation",
    "Which feature groups does the model actually need?",
    ds,
    ignores_series=True,
)

if not check_dataset_ready(ds):
    st.stop()

# What the ablation shows, per dataset (numbers are validation WAPE from <ds>_ablation.csv)
TAKEAWAYS = {
    "favorita": (
        "- **Calendar features matter most.** Adding `dow`, `month` and `day_of_month` cuts XGBoost "
        "validation WAPE by about 1.7 pp, the largest single step.\n"
        "- **`onpromotion` is a real input, not a rounding error.** Removing it from the full set costs XGBoost "
        "about 0.5 pp of WAPE (the \"all minus onpromotion\" row).\n"
        "- **PCA does not help tree models.** Compressing the sales block (`pca_xgb`, `pca_rf`) does not beat the "
        "uncompressed models, so the app keeps the full feature set."
    ),
    "m5": (
        "- **Rolling statistics matter most.** Adding the rolling means and standard deviation to the lags cuts XGBoost "
        "validation WAPE by about 2.8 pp, the largest single step.\n"
        "- **Memory and aggregates are within noise.** The `+ memory` and `+ aggregates` steps move WAPE by less "
        "than 0.1 pp, in either direction.\n"
        "- **The price assumption is cheap.** Using a 14-day-old price instead of `sell_price` costs under 0.1 pp "
        "WAPE (the \"price as of t-14\" row), so the assumption that day t's price is known in advance changes little.\n"
        "- **PCA does not help tree models.** Compressing the sales block (`pca_xgb`, `pca_rf`) does not beat the "
        "uncompressed models, so the app keeps the full feature set."
    ),
}

ABLATION_PATH = f"final_models/{ds}/ablation.csv"
REQUIRED = ["step", "kind", "model", "WAPE"]

# The takeaways do not depend on the chart, so they are shown first and always.
st.markdown("**Key takeaways** (pp = percentage points of WAPE)\n" + TAKEAWAYS.get(ds, ""))
if ds not in TAKEAWAYS:
    st.warning(f"No takeaways text is defined for dataset `{ds}`.")


def _draw_steps(steps_df: pd.DataFrame) -> None:
    st.subheader("Validation WAPE as feature groups are added")
    st.caption(
        "Cumulative rows add one feature group to the set before it. The other rows (swap / remove) change one "
        "input of the full set, e.g. drop `onpromotion` (Favorita) or use the price as of t - 14 (M5)."
    )
    step_order = list(dict.fromkeys(steps_df["step"]))
    fig = go.Figure()
    colors = {"xgb": COLOR_FORECAST, "rf": COLOR_STOCK}
    for model_name in list(dict.fromkeys(steps_df["model"])):
        part = steps_df[steps_df["model"] == model_name].drop_duplicates("step").set_index("step").reindex(step_order)
        delta = part["delta_WAPE"] if "delta_WAPE" in part.columns else pd.Series([float("nan")] * len(part), index=part.index)
        fig.add_trace(
            go.Bar(
                name=str(model_name),
                x=step_order,
                y=part["WAPE"] * 100.0,
                marker_color=colors.get(model_name),
                text=[f"{v * 100:.2f}%" if pd.notna(v) else "" for v in part["WAPE"]],
                textposition="outside",
                customdata=delta,
                hovertemplate="%{x}<br>Validation WAPE: %{y:.2f}%<br>Change vs previous step: %{customdata:+.4f}<extra>"
                + str(model_name)
                + "</extra>",
            )
        )
    lo = float(steps_df["WAPE"].min()) * 100.0
    hi = float(steps_df["WAPE"].max()) * 100.0
    pad = max((hi - lo) * 0.25, 0.5)
    fig = _apply_layout(fig, "", yaxis_title="Validation WAPE (%)", height=420)
    fig.update_layout(barmode="group", showlegend=True)
    fig.update_yaxes(range=[max(lo - pad, 0), hi + pad])
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("The y-axis does not start at zero, so the differences between steps are visible.")
    show = [c for c in ["step", "kind", "model", "n_features", "WAPE", "delta_WAPE", "NSC_3to1", "MAE", "fit_s"] if c in steps_df.columns]
    st.dataframe(steps_df[show], width="stretch", hide_index=True)


def _draw_pca(pca_df: pd.DataFrame) -> None:
    st.subheader("PCA compression (from the benchmark)")
    pca_df = pca_df.copy()
    pca_df["variant"] = pca_df["step"].astype(str).str.replace("PCA (from benchmark): ", "", regex=False)
    show_p = [c for c in ["variant", "model", "K", "WAPE", "NSC_3to1", "MAE"] if c in pca_df.columns]
    st.dataframe(
        pca_df[show_p].rename(columns={"model": "family", "K": "PCA components"}),
        width="stretch",
        hide_index=True,
    )


ab = load_ablation(ds)
results = load_results(ds)

if ab is None:
    st.warning(f"`{ABLATION_PATH}` is missing (copy `pipeline/datasets/{ds}/results/{ds}_ablation.csv` there). "
               "If you just copied it, clear the cache (press C, then Clear cache) and rerun.")
elif ab.empty:
    st.warning(f"`{ABLATION_PATH}` has no rows.")
elif not set(REQUIRED).issubset(ab.columns):
    st.warning(
        f"`{ABLATION_PATH}` is missing column(s): {', '.join(c for c in REQUIRED if c not in ab.columns)}. "
        f"Columns found: {', '.join(map(str, ab.columns))}."
    )
else:
    is_pca = ab["kind"].astype(str).str.contains("pca", case=False) | ab["step"].astype(str).str.startswith("PCA")
    steps_df = ab[~is_pca].copy()
    pca_df = ab[is_pca].copy()
    try:
        if steps_df.empty:
            st.info(f"`{ABLATION_PATH}` has no feature-group rows (kinds found: {sorted(ab['kind'].astype(str).unique())}).")
        else:
            _draw_steps(steps_df)
    except Exception as exc:  # never leave an empty section
        st.error(f"Could not draw the ablation steps: {exc!r}")
    try:
        if pca_df.empty:
            st.info(f"`{ABLATION_PATH}` has no PCA rows, so no PCA table is shown.")
        else:
            _draw_pca(pca_df)
    except Exception as exc:
        st.error(f"Could not draw the PCA table: {exc!r}")

if ab is None or ab.empty or not set(REQUIRED).issubset(ab.columns):
    # Fallback view from results.csv
    if results is None or results.empty:
        st.info(f"`final_models/{ds}/results.csv` is also missing or empty, so there is no fallback comparison.")
    else:
        sub = results[results["quick"].astype(str) == "False"].copy()
        sub = sub[sub["model"].isin(["xgb", "ctrl_xgb", "pca_xgb", "rf", "ctrl_rf", "pca_rf"])].sort_values("WAPE")
        if sub.empty:
            st.info("`results.csv` has no xgb / rf / ctrl / pca rows for the fallback comparison.")
        else:
            best_wape = float(sub["WAPE"].min())
            sub["delta_pp"] = (sub["WAPE"] - best_wape) * 100.0
            fig = go.Figure(
                go.Bar(
                    x=sub["model"],
                    y=sub["WAPE"] * 100.0,
                    marker_color=[COLOR_FORECAST if m == "xgb" else "#60A5FA" for m in sub["model"]],
                    text=[f"{w*100:.2f}% ({d:+.2f} pp)" for w, d in zip(sub["WAPE"], sub["delta_pp"])],
                    textposition="outside",
                )
            )
            _apply_layout(fig, "Validation WAPE: full features vs control vs PCA compression", yaxis_title="Validation WAPE (%)", height=380)
            st.plotly_chart(fig, width="stretch", theme=None)
            st.dataframe(sub[["model", "n_features", "K", "WAPE", "NSC_3to1", "fit_s"]], width="stretch", hide_index=True)

render_how_to_read("ablation")
