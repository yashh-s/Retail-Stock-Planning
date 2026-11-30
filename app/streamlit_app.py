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
from app.core.stocking import DEFAULT_RATIO, SLIDER_RATIOS, interpolate_k, parse_ratio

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
    if ratio_param not in SLIDER_RATIOS:  # e.g. an old link with 5:1
        ratio_param = DEFAULT_RATIO

    # "dataset" and "cost_ratio" are widget keys, which Streamlit can drop (e.g. across st.switch_page, which
    # also clears the query params). The non-widget mirrors, written every run, restore them first.
    if "dataset" not in st.session_state:
        st.session_state["dataset"] = st.session_state.get("_dataset_mirror") or ds_param
    if "cost_ratio" not in st.session_state:
        st.session_state["cost_ratio"] = st.session_state.get("_ratio_mirror") or ratio_param
    # Values from before the slider was limited to 1:1 / 3:1 / 9:1 fall back to 3:1
    if st.session_state.get("cost_ratio") not in SLIDER_RATIOS:
        st.session_state["cost_ratio"] = DEFAULT_RATIO
    if st.session_state.get("_ratio_mirror") not in (None, *SLIDER_RATIOS):
        st.session_state["_ratio_mirror"] = DEFAULT_RATIO

    st.session_state.setdefault("series_by_ds", {})
    if "series_id" in qp and qp["series_id"]:
        st.session_state["series_by_ds"].setdefault(st.session_state["dataset"], str(qp["series_id"]))

    # Dark mode is a widget key too: restore it from its mirror so it survives switch_page (e.g. Errors "Open")
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = bool(st.session_state.get("_dark_mirror", False))


LAYOUT_CSS = """
<style>
/* Top whitespace: a short, transparent header bar (the sidebar arrow lives in it) and little top padding */
[data-testid="stHeader"] { height: 2rem; min-height: 2rem; background: transparent; }
.block-container, [data-testid="stMainBlockContainer"] {
    padding-top: 2.25rem; padding-bottom: 1.5rem;
}
/* Tighter vertical rhythm: title, caption, metric rows */
[data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 0.65rem; }
[data-testid="stMarkdownContainer"] h2 { padding-top: 0.25rem; padding-bottom: 0.15rem; margin-bottom: 0.4rem; }
[data-testid="stMarkdownContainer"] h3, [data-testid="stHeading"] h3 { padding-top: 0.5rem; padding-bottom: 0.25rem; }
[data-testid="stCaptionContainer"] { margin-top: 0; }
hr { margin: 0.5rem 0; }
/* The CSS blocks themselves are st.markdown elements: do not let them take a row (and a gap) at the top */
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdownContainer"] > style),
[data-testid="element-container"]:has(> [data-testid="stMarkdownContainer"] > style) { display: none; }
</style>
"""

# Dark mode: Streamlit has no public runtime theme switch, so every element type is themed with CSS.
# Selectors use data-testid / BaseWeb attributes. Popovers and menus render in a portal outside .stApp,
# so they are not scoped under it.
DARK_CSS = """
<style>
:root { color-scheme: dark; }
/* Surfaces */
.stApp, [data-testid="stApp"], [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"], [data-testid="stBottom"], [data-testid="stBottom"] > div {
    background-color: #0E1117; color: #E2E8F0;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stHeader"] *, [data-testid="stSidebarCollapseButton"] *, [data-testid="stExpandSidebarButton"] *,
[data-testid="stSidebarCollapsedControl"] * { color: #E2E8F0 !important; }
[data-testid="stSidebar"], [data-testid="stSidebarContent"], [data-testid="stSidebarHeader"],
[data-testid="stSidebarUserContent"] { background-color: #161B22; color: #E2E8F0; }
/* Text (not span/div globally: the metric delta keeps Streamlit's own green / red / grey) */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp label, .stApp legend,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] *,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *, [data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
[data-testid="stSidebarNav"] *, [data-testid="stPageLink"] *, [data-testid="stSidebarNavLink"] *,
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *,
[data-testid="stTickBar"] *, [data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"],
[data-testid="stRadio"] label *, [data-testid="stCheckbox"] label *, [data-testid="stToggle"] label * { color: #E2E8F0; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #A8B3C4; }
hr, [data-testid="stDivider"] hr { border-color: #30363D !important; }
a, a * { color: #93C5FD; }
/* Help "?" icons and tooltips */
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { color: #CBD5E1 !important; fill: #CBD5E1 !important; opacity: 1 !important; }
[data-baseweb="tooltip"] > div, [data-baseweb="tooltip"] [role="tooltip"], [data-testid="stTooltipContent"] {
    background-color: #1F2937 !important; color: #F1F5F9 !important; border: 1px solid #475569;
}
[data-testid="stTooltipContent"] * { color: #F1F5F9 !important; }
/* Metric cards: the bordered container carries the border; the metric itself is transparent */
[data-testid="stMetric"] { background-color: transparent; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #30363D !important; }
/* Metric delta: neutral translucent pill, Streamlit's own text colour (green / red / grey) stays */
[data-testid="stMetricDelta"] { background-color: rgba(148, 163, 184, 0.16) !important; border-radius: 0.5rem; }
[data-testid="stMetricDelta"] *, [data-testid="stMetricDelta"] svg { color: inherit !important; background: transparent !important; }
/* Good / bad / neutral delta text, lighter for dark backgrounds. bordered_metric() tags each card's container
   with a key class (st-key-mtone_good_..., _bad_, _neutral_) from delta_color and the delta's sign. */
[class*="st-key-mtone_good_"] [data-testid="stMetricDelta"] { color: #4ade80 !important; }
[class*="st-key-mtone_bad_"] [data-testid="stMetricDelta"] { color: #f87171 !important; }
[class*="st-key-mtone_neutral_"] [data-testid="stMetricDelta"] { color: #CBD5E1 !important; }
[data-testid="stMetricDelta"] svg { fill: currentColor !important; }
/* Select boxes, dropdown popovers and menus */
[data-baseweb="select"] > div, [data-baseweb="select"] div[value] { background-color: #1F2937; border-color: #30363D; color: #E2E8F0; }
[data-baseweb="select"] *, [data-baseweb="select"] input { color: #E2E8F0 !important; -webkit-text-fill-color: #E2E8F0; }
[data-baseweb="select"] svg { fill: #CBD5E1; }
/* Sidebar select boxes: Streamlit gives sidebar widgets their own (light) background, so override it there too */
[data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="select"] div[value] {
    background-color: #1F2937 !important; border-color: #475569 !important; color: #E2E8F0 !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: #CBD5E1 !important; color: #CBD5E1 !important; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], ul[role="listbox"],
[data-baseweb="popover"] [data-baseweb="menu"] ul { background-color: #1F2937 !important; color: #E2E8F0 !important; }
[data-baseweb="popover"] li, [data-baseweb="menu"] li, ul[role="listbox"] li, [role="option"] { background-color: #1F2937 !important; color: #E2E8F0 !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="menu"] li:hover, [role="option"]:hover, [role="option"][aria-selected="true"] {
    background-color: #30363D !important;
}
/* Text and number inputs */
[data-baseweb="input"], [data-baseweb="base-input"], [data-testid="stNumberInputContainer"], [data-baseweb="textarea"] {
    background-color: #1F2937 !important; border-color: #30363D !important;
}
[data-baseweb="input"] input, [data-baseweb="base-input"] input, [data-testid="stNumberInput"] input, textarea {
    background-color: #1F2937 !important; color: #E2E8F0 !important; -webkit-text-fill-color: #E2E8F0;
}
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] { background-color: #30363D !important; color: #E2E8F0 !important; }
[data-testid="stNumberInputStepUp"] *, [data-testid="stNumberInputStepDown"] * { color: #E2E8F0 !important; fill: #E2E8F0 !important; }
/* Buttons (secondary, form submit, download); primary keeps the accent colour */
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"], [data-testid="stDownloadButton"] button,
[data-testid="stBaseButton-minimal"] {
    background-color: #1F2937; color: #E2E8F0; border-color: #475569;
}
[data-testid="stBaseButton-secondary"] *, [data-testid="stBaseButton-secondaryFormSubmit"] *, [data-testid="stDownloadButton"] button *,
[data-testid="stBaseButton-minimal"] * { color: #E2E8F0; }
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseButton-secondaryFormSubmit"]:hover, [data-testid="stDownloadButton"] button:hover {
    background-color: #30363D; border-color: #93C5FD;
}
[data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-primaryFormSubmit"] * { color: #FFFFFF; }
/* Expanders and tabs */
[data-testid="stExpander"], [data-testid="stExpander"] details { background-color: #161B22; border-color: #30363D; }
[data-testid="stExpander"] summary:hover { background-color: #1F2937; }
[data-baseweb="tab-list"], [data-baseweb="tab-panel"] { background-color: transparent; }
button[role="tab"], button[role="tab"] * { color: #CBD5E1; }
button[role="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] * { color: #FFFFFF; }
/* Alerts (info / warning / success / error): ONE solid dark box on the outer element, everything inside it
   transparent with light text. Streamlit paints the alert background on an inner element, so the colour is
   forced on both and the inner paint is removed; a neutral dark box is the fallback if the type is not matched. */
[data-testid="stAlert"] { background-color: #1F2937 !important; color: #F1F5F9 !important; border: 1px solid #475569; border-radius: 0.5rem; }
[data-testid="stAlert"] * { background-color: transparent !important; color: #F1F5F9 !important; }
[data-testid="stAlert"] svg { fill: currentColor !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) { background-color: #12304f !important; border-color: #2f6fb5; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { background-color: #3d3208 !important; border-color: #a8841f; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) { background-color: #10331c !important; border-color: #2f8a45; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { background-color: #451a1a !important; border-color: #b83b36; }
[data-testid="stException"], [data-testid="stException"] * { color: #F1F5F9; background-color: rgba(248, 81, 73, 0.15); }
/* Code */
code, [data-testid="stMarkdownContainer"] code { background-color: #1F2937 !important; color: #93C5FD !important; }
pre, [data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCodeBlock"], [data-testid="stCodeBlock"] pre {
    background-color: #161B22 !important; color: #E2E8F0 !important;
}
/* st.dataframe is drawn on a canvas, so its colours cannot be set from CSS. Workaround: invert the light
   grid (and rotate the hue back), which gives a dark grid with the original hues. Styler colours written
   for the light theme invert along with it. */
[data-testid="stDataFrame"] { filter: invert(1) hue-rotate(180deg); }
/* st.json (the run manifest) is drawn with dark-on-light inline colours: invert it like the dataframe */
[data-testid="stJson"] { background-color: #FFFFFF; filter: invert(1) hue-rotate(180deg); border-radius: 0.5rem; }
/* st.latex formulas and spinner text */
[data-testid="stLatex"], [data-testid="stLatex"] *, .katex, .katex * { color: #E2E8F0 !important; }
[data-testid="stSpinner"], [data-testid="stSpinner"] * { color: #E2E8F0 !important; }
/* st.table, if used */
[data-testid="stTable"] table, [data-testid="stTable"] th, [data-testid="stTable"] td { background-color: #161B22; color: #E2E8F0; border-color: #30363D; }
/* Plotly modebar and tooltips outside the figure */
.modebar-btn path { fill: #CBD5E1 !important; }
.js-plotly-plot .plotly .main-svg { background: transparent !important; }
</style>
"""


def _apply_theme_css() -> None:
    """Layout CSS on every page; DARK_CSS on top when the Dark mode toggle is on."""
    st.markdown(LAYOUT_CSS, unsafe_allow_html=True)
    if st.session_state.get("dark_mode", False):
        st.markdown(DARK_CSS, unsafe_allow_html=True)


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


# Pages that use the selected series: only these show the store/product pickers and Random series.
SERIES_PAGES = {"Forecast explorer", "Stocking planner", "What-if simulator", "Why this forecast"}


def _take_pending() -> str | None:
    """Pop a programmatic series change and return its series_id.

    {"dataset": ds, "series_id": sid} comes from Random series, Errors "Open" or a heatmap click. The dataset is
    written to the "dataset" widget key here, so this MUST run before the Dataset radio is created.
    """
    pending_req = st.session_state.pop("pending_series", None)
    if isinstance(pending_req, dict):
        if pending_req.get("dataset") in ("favorita", "m5"):
            st.session_state["dataset"] = pending_req["dataset"]
        return pending_req.get("series_id")
    return pending_req


def _render_header() -> tuple[str, str]:
    """Header row on every page: Dataset | Cost ratio (+ tau, k) | Dark mode. Returns (dataset, ratio)."""

    def _fmt_ds(val: str) -> str:
        label = DATASET_LABELS[val]
        return label if dataset_available(val) else f"{label} (coming soon)"

    c_ds, c_ratio, c_dark = st.columns([3, 4, 2], vertical_alignment="top")
    with c_ds:
        ds = st.radio(
            "Dataset",
            options=["favorita", "m5"],
            format_func=_fmt_ds,
            key="dataset",
            horizontal=True,
        )
    with c_ratio:
        ratio = st.select_slider(
            "Cost ratio (lost sale : leftover)",
            options=SLIDER_RATIOS,
            key="cost_ratio",
            help=TOOLTIPS["cost_ratio"],
        )
        c_u, c_o = parse_ratio(ratio)
        if dataset_available(ds):
            k_val, tau_val, _ = interpolate_k(load_k_table(ds), c_u, c_o, model="xgb")
            st.caption(f"τ = {tau_val:.2f}, k = {k_val:.2f}")
        else:
            st.caption(f"τ = {c_u / (c_u + c_o):.2f}")
    with c_dark:
        _, c_toggle = st.columns([1, 2])  # spacer pushes the toggle to the right
        with c_toggle:
            st.toggle("Dark mode", key="dark_mode")
    st.divider()

    # Non-widget mirrors of the widget keys (restored by _init_session_state if the widget keys vanish)
    st.session_state["_dataset_mirror"] = ds
    st.session_state["_ratio_mirror"] = ratio
    st.session_state["_dark_mirror"] = bool(st.session_state.get("dark_mode", False))
    return ds, ratio


def _render_sidebar(ds: str, ratio: str, pending: str | None, show_pickers: bool) -> None:
    """Series pickers + Random series (series pages only) and the test-window caption.

    st.session_state["series_id"] is set on every page: from the pickers when shown, else from series_by_ds.
    """
    with st.sidebar:
        meta = load_eval_series_meta(ds) if dataset_available(ds) else None
        if meta is not None and not meta.empty:
            valid = set(meta["series_id"])
            saved_sid = st.session_state["series_by_ds"].get(ds)
            if not saved_sid or saved_sid not in valid:
                saved_sid = get_default_series(meta, ds)
            if pending is not None and str(pending) not in valid:
                pending = None

            if show_pickers:
                # Pickers hidden on the previous run lost their widget state (or kept a stale value): force them
                # back to the saved series, exactly like a pending change.
                force = pending if pending is not None else (
                    saved_sid if not st.session_state.get("_pickers_shown", False) else None
                )
                sid = _series_pickers(ds, meta, saved_sid, str(force) if force is not None else None)
                st.session_state["series_by_ds"][ds] = sid

                if st.button("Random series", width="stretch"):
                    rand_row = meta.iloc[random.randrange(len(meta))]
                    st.session_state["pending_series"] = {"dataset": ds, "series_id": str(rand_row["series_id"])}
                    st.rerun()
            else:
                sid = str(pending) if pending is not None else saved_sid
                st.session_state["series_by_ds"][ds] = sid
            st.session_state["_pickers_shown"] = show_pickers
            st.session_state["series_id"] = sid
            if show_pickers:
                st.divider()
        else:
            st.session_state["series_id"] = None
            if show_pickers:
                st.caption("No series metadata loaded for this dataset.")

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
_pending_sid = _take_pending()  # before the Dataset radio exists (it may set the "dataset" key)
_ds_sel, _ratio_sel = _render_header()
_render_sidebar(_ds_sel, _ratio_sel, _pending_sid, show_pickers=pg.title in SERIES_PAGES)
_apply_theme_css()
pg.run()
