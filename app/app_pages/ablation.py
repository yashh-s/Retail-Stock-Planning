"""Feature ablation (Analysis A): which feature groups and PCA compressions matter."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.core.charts import COLOR_ACTUAL, COLOR_FORECAST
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

ab = load_ablation(ds)
results = load_results(ds)

if ab is not None and not ab.empty:
    st.subheader("Validation WAPE across feature configurations")
    fig = go.Figure(
        go.Bar(
            x=ab.iloc[:, 0].astype(str),
            y=ab.iloc[:, 1] * 100.0,
            marker_color=COLOR_FORECAST,
            text=[f"{v * 100:.2f}%" for v in ab.iloc[:, 1]],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=380,
        yaxis_title="Validation WAPE (%)",
        margin=dict(l=16, r=16, t=32, b=24),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(ab, use_container_width=True, hide_index=True)
else:
    st.info("Dedicated `ablation.csv` has not been exported for this dataset yet. Showing PCA & control feature-set comparison from `results.csv`.")
    if results is not None and not results.empty:
        sub = results[results["quick"].astype(str) == "False"].copy()
        sub = sub[sub["model"].isin(["xgb", "ctrl_xgb", "pca_xgb", "rf", "ctrl_rf", "pca_rf"])].sort_values("WAPE")
        if not sub.empty:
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
            fig.update_layout(
                title=dict(text="Validation WAPE: full features vs control vs PCA compression", font=dict(color=COLOR_ACTUAL)),
                template="plotly_white",
                height=380,
                yaxis_title="Validation WAPE (%)",
                margin=dict(l=16, r=16, t=48, b=24),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                sub[["model", "n_features", "K", "WAPE", "NSC_3to1", "fit_s"]],
                use_container_width=True,
                hide_index=True,
            )

st.markdown(
    "**Key takeaways:**\n"
    "- Recent sales lags and rolling windows carry most of the signal, while calendar, promotion, and static store/family features refine seasonal and store-level predictions.\n"
    "- Compressing the continuous sales block with PCA (`pca_xgb`, `pca_rf`) reduces feature count with only a modest WAPE increase."
)

render_how_to_read("ablation")
