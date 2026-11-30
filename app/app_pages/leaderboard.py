"""Model leaderboard: compare all models and baselines on accuracy, stocking cost, and speed."""
from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from app.core.charts import leaderboard_wape_chart, wape_vs_time_chart
from app.core.data import load_results, load_test_scores
from app.core.ui import bordered_metric, check_dataset_ready, render_how_to_read, render_page_header

ds = st.session_state["dataset"]

render_page_header(
    "Model leaderboard",
    "Which model is best, and at what training and memory cost?",
    ds,
    ignores_series=True,
)

if not check_dataset_ready(ds):
    st.stop()

scores = load_test_scores(ds)
results = load_results(ds)

# Build one row per model (+ baselines)
base_models = {"naive14", "wkmean4"}
ab = scores[scores["method"].isin(["A", "B"])].copy()
models_list = [m for m in ab["model"].unique()]

rows = []
for m in models_list:
    m_a1 = ab[(ab["model"] == m) & (ab["method"] == "A") & (ab["ratio"] == "1:1")]
    m_a3 = ab[(ab["model"] == m) & (ab["method"] == "A") & (ab["ratio"] == "3:1")]
    m_a9 = ab[(ab["model"] == m) & (ab["method"] == "A") & (ab["ratio"] == "9:1")]
    m_b1 = ab[(ab["model"] == m) & (ab["method"] == "B") & (ab["ratio"] == "1:1")]
    m_b3 = ab[(ab["model"] == m) & (ab["method"] == "B") & (ab["ratio"] == "3:1")]
    m_b9 = ab[(ab["model"] == m) & (ab["method"] == "B") & (ab["ratio"] == "9:1")]

    if m_a1.empty:
        continue
    r0 = m_a1.iloc[0]
    row = {
        "model": m,
        "is_baseline": m in base_models,
        "is_winner": m == "xgb",
        "WAPE": float(r0["WAPE"]),
        "MAE": float(r0["MAE"]),
        "RMSE": float(r0["RMSE"]),
        "NSC 1:1 (q=yhat)": float(m_a1["NSC"].iloc[0]),
        "NSC 1:1 (q=k*yhat)": float(m_b1["NSC"].iloc[0]) if not m_b1.empty else None,
        "NSC 3:1 (q=yhat)": float(m_a3["NSC"].iloc[0]) if not m_a3.empty else None,
        "NSC 3:1 (q=k*yhat)": float(m_b3["NSC"].iloc[0]) if not m_b3.empty else None,
        "NSC 9:1 (q=yhat)": float(m_a9["NSC"].iloc[0]) if not m_a9.empty else None,
        "NSC 9:1 (q=k*yhat)": float(m_b9["NSC"].iloc[0]) if not m_b9.empty else None,
    }
    if results is not None and not results.empty:
        res_m = results[(results["model"] == m) & (results["quick"].astype(str) == "False")]
        if not res_m.empty:
            rr = res_m.iloc[0]
            row["fit_s"] = float(rr["fit_s"]) if pd.notna(rr["fit_s"]) else None
            row["model_size_mb"] = float(rr["model_size_mb"]) if pd.notna(rr["model_size_mb"]) else None
            row["device"] = str(rr["device"]) if pd.notna(rr["device"]) else "-"
            row["params"] = str(rr["params"]) if pd.notna(rr["params"]) else "{}"
    rows.append(row)

board = pd.DataFrame(rows).sort_values("WAPE", ascending=True).reset_index(drop=True)

winner_row = board[board["is_winner"]].iloc[0] if (board["is_winner"]).any() else board.iloc[0]
best_base = board[board["is_baseline"]].iloc[0] if (board["is_baseline"]).any() else None

k1, k2, k3, k4 = st.columns(4)
bordered_metric(k1, 
    "Final model (chosen on validation)",
    str(winner_row["model"]),
    delta=f"Test WAPE {winner_row['WAPE']*100:.1f}%",
    delta_color="off",
    help="The final model was picked on validation data before the test window was scored. "
    "The table below is sorted by test WAPE, so another row can be lower on test.",
)
if best_base is not None:
    gain = (best_base["WAPE"] - winner_row["WAPE"]) * 100.0
    bordered_metric(k2, "Final model gain over best baseline", f"{gain:.1f} pp", delta=f"vs {best_base['model']} ({best_base['WAPE']*100:.1f}%)", delta_color="off")
else:
    bordered_metric(k2, "Models compared", f"{len(board)}")
bordered_metric(k3, "Final model NSC (3:1, q = k·yhat)", f"{winner_row['NSC 3:1 (q=k*yhat)']:.3f}")
fit_txt = f"{winner_row['fit_s']:.1f}s" if pd.notna(winner_row.get("fit_s")) else "-"
size_txt = f"{winner_row['model_size_mb']:.1f} MB" if pd.notna(winner_row.get("model_size_mb")) else "-"
bordered_metric(k4, "Final model fit time & size", fit_txt, delta=size_txt, delta_color="off")

ch1, ch2 = st.columns(2)
with ch1:
    st.plotly_chart(leaderboard_wape_chart(board, "Test WAPE across all models and baselines"), width="stretch", theme=None)
with ch2:
    if "fit_s" in board.columns:
        st.plotly_chart(wape_vs_time_chart(board, "Accuracy vs training time", final_model=str(winner_row["model"])), width="stretch", theme=None)

st.subheader("Full test comparison table")
disp = board.drop(columns=["is_baseline", "is_winner", "params"], errors="ignore").copy()
disp["WAPE"] = (disp["WAPE"] * 100.0).map(lambda x: f"{x:.1f}%")
for c in ["MAE", "RMSE"]:
    disp[c] = disp[c].map(lambda x: f"{x:,.1f}")
for c in [col for col in disp.columns if col.startswith("NSC")]:
    disp[c] = disp[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "-")
if "fit_s" in disp.columns:
    disp["fit_s"] = disp["fit_s"].map(lambda x: f"{x:.1f}s" if pd.notna(x) else "-")
if "model_size_mb" in disp.columns:
    disp["model_size_mb"] = disp["model_size_mb"].map(lambda x: f"{x:.1f} MB" if pd.notna(x) else "-")

def _highlight_rows(row_s):
    idx = row_s.name
    if board.loc[idx, "is_winner"]:
        return ["background-color: #EFF6FF; font-weight: 600"] * len(row_s)
    if board.loc[idx, "is_baseline"]:
        return ["color: #6B7280; background-color: #F9FAFB"] * len(row_s)
    return [""] * len(row_s)

st.caption(
    "Sorted by test WAPE. The highlighted row is the **Final model (chosen on validation)**; "
    "grey rows are baselines."
)
st.caption(
    "The final model is chosen on validation; test differences of a few tenths of a point between close models "
    "are within noise."
)
st.dataframe(disp.style.apply(_highlight_rows, axis=1), width="stretch", hide_index=True)

with st.expander("Chosen hyperparameters and 'simplest within 1%' rule", expanded=False):
    st.caption(
        "Each model's hyperparameters were selected on validation data only. "
        "When two configurations scored within 1% relative WAPE of the best, the simpler configuration was chosen."
    )
    for _, r in board[~board["is_baseline"]].iterrows():
        params_str = r.get("params", "{}")
        try:
            params_obj = json.loads(params_str)
        except Exception:
            params_obj = params_str
        st.markdown(f"- **{r['model']}**: `{params_obj}`")

render_how_to_read("leaderboard")
