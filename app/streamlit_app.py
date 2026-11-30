"""Stock Planner: multi-page Streamlit app for 14-day-ahead retail stock planning."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.core.data import (
    DATASET_LABELS,
    dataset_available,
    format_date,
    get_default_series,
    load_k_table,
    load_series_meta,
    load_split_summary,
)
from app.core.glossary import TOOLTIPS
from app.core.stocking import DEFAULT_RATIO, RATIO_OPTIONS, interpolate_k, parse_ratio

st.set_page_config(
    page_title="Stock Planner",
    page_icon=":material/inventory_2:",
    layout="wide",
)


def _init_session_state() -> None:
    qp = st.query_params
    ds_param = qp.get("dataset", "favorita")
    if ds_param not in ("favorita", "m5"):
        ds_param = "favorita"
    st.session_state.setdefault("dataset", ds_param)

    ratio_param = qp.get("ratio", DEFAULT_RATIO)
    if ratio_param not in RATIO_OPTIONS:
        ratio_param = DEFAULT_RATIO
    st.session_state.setdefault("cost_ratio", ratio_param)

    st.session_state.setdefault("series_by_ds", {})
    if "series_id" in qp and qp["series_id"]:
        st.session_state["series_by_ds"].setdefault(st.session_state["dataset"], str(qp["series_id"]))

    st.session_state.setdefault("dark_mode", False)


def _apply_theme_css() -> None:
    if not st.session_state.get("dark_mode", False):
        return
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0E1117;
            color: #F1F5F9;
        }
        [data-testid="stSidebar"] {
            background-color: #161B22;
            color: #F1F5F9;
        }
        [data-testid="stSidebar"] * {
            color: #F1F5F9;
        }
        [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #161B22;
            border-color: #30363D !important;
        }
        .stMarkdown, .stCaption, h1, h2, h3, h4, p, label, span {
            color: #F1F5F9;
        }
        code {
            background-color: #1F2937 !important;
            color: #93C5FD !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> None:
    with st.sidebar:
        st.toggle("Dark mode", key="dark_mode", icon=":material/dark_mode:")
        st.divider()

        def _fmt_ds(val: str) -> str:
            label = DATASET_LABELS[val]
            return label if dataset_available(val) else f"{label} (coming soon)"

        ds = st.segmented_control(
            "Dataset",
            options=["favorita", "m5"],
            format_func=_fmt_ds,
            key="dataset",
        )
        if not ds:
            ds = "favorita"
            st.session_state["dataset"] = ds

        meta = load_series_meta(ds) if dataset_available(ds) else None
        if meta is not None and not meta.empty:
            saved_sid = st.session_state["series_by_ds"].get(ds)
            if not saved_sid or saved_sid not in set(meta["series_id"]):
                saved_sid = get_default_series(meta, ds)
                st.session_state["series_by_ds"][ds] = saved_sid

            if ds == "favorita":
                stores = sorted(meta["store_nbr"].unique(), key=lambda x: int(x) if x.isdigit() else x)
                cur_row = meta[meta["series_id"] == saved_sid].iloc[0]
                store_idx = stores.index(cur_row["store_nbr"]) if cur_row["store_nbr"] in stores else 0
                sel_store = st.selectbox("Store", stores, index=store_idx, key="sb_store_fav")

                fams = sorted(meta[meta["store_nbr"] == sel_store]["family"].unique())
                fam_idx = fams.index(cur_row["family"]) if cur_row["family"] in fams else 0
                sel_fam = st.selectbox("Product family", fams, index=fam_idx, key="sb_fam_fav")

                match = meta[(meta["store_nbr"] == sel_store) & (meta["family"] == sel_fam)]
                if not match.empty:
                    st.session_state["series_by_ds"][ds] = str(match.iloc[0]["series_id"])
            else:
                stores = sorted(meta["store_id"].unique())
                cur_row = meta[meta["series_id"] == saved_sid].iloc[0]
                store_idx = stores.index(cur_row["store_id"]) if cur_row["store_id"] in stores else 0
                sel_store = st.selectbox("Store", stores, index=store_idx, key="sb_store_m5")

                cats = sorted(meta[meta["store_id"] == sel_store]["cat_id"].unique())
                cat_idx = cats.index(cur_row["cat_id"]) if cur_row["cat_id"] in cats else 0
                sel_cat = st.selectbox("Category", cats, index=cat_idx, key="sb_cat_m5")

                items = sorted(
                    meta[(meta["store_id"] == sel_store) & (meta["cat_id"] == sel_cat)]["item_id"].unique()
                )
                item_idx = items.index(cur_row["item_id"]) if cur_row["item_id"] in items else 0
                sel_item = st.selectbox("Item", items, index=item_idx, key="sb_item_m5")

                match = meta[
                    (meta["store_id"] == sel_store)
                    & (meta["cat_id"] == sel_cat)
                    & (meta["item_id"] == sel_item)
                ]
                if not match.empty:
                    st.session_state["series_by_ds"][ds] = str(match.iloc[0]["series_id"])

            if st.button("Random series", use_container_width=True, icon=":material/shuffle:"):
                rand_row = meta.iloc[random.randrange(len(meta))]
                st.session_state["series_by_ds"][ds] = str(rand_row["series_id"])
                st.rerun()

            st.session_state["series_id"] = st.session_state["series_by_ds"][ds]
        else:
            st.session_state["series_id"] = None
            st.caption("No series metadata loaded for this dataset.")

        st.divider()
        ratio = st.select_slider(
            "Cost ratio (lost sale : leftover)",
            options=RATIO_OPTIONS,
            key="cost_ratio",
            help=TOOLTIPS["cost_ratio"],
        )
        c_u, c_o = parse_ratio(ratio)
        if dataset_available(ds):
            k_table = load_k_table(ds)
            k_val, tau_val, _ = interpolate_k(k_table, c_u, c_o, model="xgb")
            st.caption(f"τ = {tau_val:.2f}, k = {k_val:.2f}")
        else:
            st.caption(f"τ = {c_u / (c_u + c_o):.2f}")

        st.divider()
        split = load_split_summary(ds) if dataset_available(ds) else None
        if split:
            st.caption(
                f"Test window: {format_date(split['test_start'])} – {format_date(split['test_end'])} "
                f"({split['n_test']} days)"
            )
        st.caption("Test data was used once; nothing here is tuned on it.")

        # Sync URL query params
        st.query_params["dataset"] = ds
        st.query_params["ratio"] = ratio
        if st.session_state.get("series_id"):
            st.query_params["series_id"] = st.session_state["series_id"]


_init_session_state()

pages = {
    "Overview": [
        st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
    ],
    "Plan stock": [
        st.Page("app_pages/explorer.py", title="Forecast explorer", icon=":material/show_chart:"),
        st.Page("app_pages/planner.py", title="Stocking planner", icon=":material/inventory_2:"),
        st.Page("app_pages/what_if.py", title="What-if simulator", icon=":material/tune:"),
    ],
    "Understand the model": [
        st.Page("app_pages/explain.py", title="Why this forecast", icon=":material/waterfall_chart:"),
        st.Page("app_pages/errors.py", title="Where it goes wrong", icon=":material/troubleshoot:"),
        st.Page("app_pages/ablation.py", title="Feature ablation", icon=":material/science:"),
    ],
    "Compare models": [
        st.Page("app_pages/leaderboard.py", title="Model leaderboard", icon=":material/leaderboard:"),
    ],
    "Reference": [
        st.Page("app_pages/method.py", title="Method and rules", icon=":material/menu_book:"),
    ],
}

pg = st.navigation(pages)
_render_sidebar()
_apply_theme_css()
st.title("Stock Planner")
st.caption("Forecast and stock decisions, 14 days ahead.")
pg.run()
