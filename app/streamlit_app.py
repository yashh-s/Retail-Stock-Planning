"""Stock Planner: multi-page Streamlit app for 14-day-ahead retail stock planning."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.core.data import (
    DATASET_LABELS,
    dataset_available,
    format_date,
    get_default_series,
    load_eval_series_meta,
    load_k_table,
    load_series_meta,
    load_split_summary,
)
from app.core.model import load_xgb_bundle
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
    ratio_param = qp.get("ratio", DEFAULT_RATIO)
    if ratio_param not in RATIO_OPTIONS:
        ratio_param = DEFAULT_RATIO

    # "dataset" and "cost_ratio" are widget keys, which Streamlit can drop (e.g. across st.switch_page, which
    # also clears the query params). The non-widget mirrors, written every run, restore them first.
    if "dataset" not in st.session_state:
        st.session_state["dataset"] = st.session_state.get("_dataset_mirror") or ds_param
    if "cost_ratio" not in st.session_state:
        st.session_state["cost_ratio"] = st.session_state.get("_ratio_mirror") or ratio_param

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


def _seed_select(key: str, options: list, preferred) -> None:
    """Make st.session_state[key] a valid option before its selectbox is created.

    Widget state is dropped when a widget is not rendered (e.g. while the other dataset is shown), so a
    missing or stale value is re-seeded from the preferred value, else the first option.
    """
    if st.session_state.get(key) not in options:
        st.session_state[key] = preferred if preferred in options else options[0]


def _series_pickers(ds: str, meta: pd.DataFrame, saved_sid: str, pending: str | None) -> str | None:
    """Create the store/category/item selectboxes and return the selected series_id.

    A pending series (Random series, Errors "Open") is applied by setting the widget keys from series_meta
    BEFORE the widgets exist; Streamlit forbids changing a widget key after the widget is created.
    """
    levels = (
        [("store_nbr", "Store", "sb_store_fav"), ("family", "Product family", "sb_fam_fav")]
        if ds == "favorita"
        else [
            ("store_id", "Store", "sb_store_m5"),
            ("cat_id", "Category", "sb_cat_m5"),
            ("item_id", "Item", "sb_item_m5"),
        ]
    )
    target = meta[meta["series_id"] == (pending or saved_sid)]
    target_row = target.iloc[0] if not target.empty else meta.iloc[0]
    if pending and not target.empty:
        for col, _, key in levels:
            st.session_state[key] = target_row[col]

    sub = meta
    for i, (col, label, key) in enumerate(levels):
        opts = list(sub[col].unique())
        if i == 0 and ds == "favorita":
            opts.sort(key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)))
        else:
            opts.sort()
        _seed_select(key, opts, target_row[col])
        chosen = st.selectbox(label, opts, key=key)
        sub = sub[sub[col] == chosen]
    return str(sub.iloc[0]["series_id"]) if not sub.empty else None


def _render_sidebar() -> None:
    # A programmatic series change ({"dataset": ds, "series_id": sid}, from Random series, Errors "Open" or a
    # heatmap click) is stored here and applied below, before the widgets are created, then cleared.
    pending_req = st.session_state.pop("pending_series", None)
    pending = None
    if isinstance(pending_req, dict):
        if pending_req.get("dataset") in ("favorita", "m5"):
            st.session_state["dataset"] = pending_req["dataset"]  # before the Dataset radio exists
        pending = pending_req.get("series_id")
    elif pending_req is not None:
        pending = pending_req

    with st.sidebar:
        st.toggle("Dark mode", key="dark_mode")
        st.divider()

        def _fmt_ds(val: str) -> str:
            label = DATASET_LABELS[val]
            return label if dataset_available(val) else f"{label} (coming soon)"

        ds = st.radio(
            "Dataset",
            options=["favorita", "m5"],
            format_func=_fmt_ds,
            key="dataset",
            horizontal=True,
        )

        meta = load_eval_series_meta(ds) if dataset_available(ds) else None
        if meta is not None and not meta.empty:
            saved_sid = st.session_state["series_by_ds"].get(ds)
            if not saved_sid or saved_sid not in set(meta["series_id"]):
                saved_sid = get_default_series(meta, ds)
            if pending is not None and str(pending) not in set(meta["series_id"]):
                pending = None

            sid = _series_pickers(ds, meta, saved_sid, str(pending) if pending is not None else None)
            st.session_state["series_by_ds"][ds] = sid

            if st.button("Random series", width="stretch"):
                rand_row = meta.iloc[random.randrange(len(meta))]
                st.session_state["pending_series"] = {"dataset": ds, "series_id": str(rand_row["series_id"])}
                st.rerun()

            st.session_state["series_id"] = sid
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

        # Non-widget mirrors of the widget keys (restored by _init_session_state if the widget keys vanish)
        st.session_state["_dataset_mirror"] = ds
        st.session_state["_ratio_mirror"] = ratio

        # Sync URL query params
        st.query_params["dataset"] = ds
        st.query_params["ratio"] = ratio
        if st.session_state.get("series_id"):
            st.query_params["series_id"] = st.session_state["series_id"]


@st.cache_resource(show_spinner="Loading datasets...")
def _preload_small_tables(ds: str) -> bool:
    """Load a dataset's small tables and the live model once per server process (not once per page)."""
    load_series_meta(ds)
    load_k_table(ds)
    load_split_summary(ds)
    load_xgb_bundle(ds)
    return True


_init_session_state()
for _ds in DATASET_LABELS:
    if dataset_available(_ds):
        _preload_small_tables(_ds)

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
pg.run()
