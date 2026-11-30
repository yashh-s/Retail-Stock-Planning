"""Shared UI helpers for consistent page layout, badges, and empty states."""
from __future__ import annotations

import hashlib

import streamlit as st

from app.core.data import dataset_available, dataset_badge, load_series_meta
from app.core.glossary import HOW_TO_READ


def series_scope_caption(ds: str) -> str:
    """'<Dataset> · <store> · <product/item> · cost ratio <ratio>' for the selected series."""
    parts = [dataset_badge(ds)]
    sid = st.session_state.get("series_id")
    meta = load_series_meta(ds) if sid else None
    if meta is not None and not meta.empty:
        row = meta[meta["series_id"] == str(sid)]
        if not row.empty:
            r = row.iloc[0]
            parts += [f"Store {r['store_nbr']}", str(r["family"])] if ds == "favorita" else [str(r["store_id"]), str(r["item_id"])]
    parts.append(f"cost ratio {st.session_state.get('cost_ratio', '')}")
    return " · ".join(parts)


def render_page_header(title: str, question: str, ds: str, ignores_series: bool = False) -> None:
    """Page title, the series caption (series pages only, i.e. ignores_series=False) and the page question."""
    badge = dataset_badge(ds)
    st.markdown(f"## {title} &nbsp; `{badge}`")
    if not ignores_series:
        st.caption(series_scope_caption(ds))
    st.caption(question)


def render_how_to_read(page_key: str) -> None:
    text = HOW_TO_READ.get(page_key)
    if text:
        with st.expander("How to read this", expanded=False):
            st.markdown(text)


def check_dataset_ready(ds: str) -> bool:
    if dataset_available(ds):
        return True
    st.info(
        f"Not available for **{dataset_badge(ds)}** yet. "
        f"Populate `final_models/{ds}/` using `pipeline.benchmark.final_test` to enable all views."
    )
    return False


def _delta_tone(delta, delta_color: str) -> str:
    """good / bad / neutral, the way st.metric colours a delta (a leading '-' means negative)."""
    if delta is None or delta_color == "off":
        return "neutral"
    negative = str(delta).strip().startswith(("-", "−")) if isinstance(delta, str) else float(delta) < 0
    good = (not negative) if delta_color == "normal" else negative  # "inverse" flips it
    return "good" if good else "bad"


def bordered_metric(target, label: str, value, **kwargs) -> None:
    """st.metric inside a bordered container (st.metric(border=True) needs a newer Streamlit).

    `target` is st or a column, e.g. bordered_metric(col1, "Label", "1.0"). The container gets a key, so its
    CSS class (st-key-mtone_<tone>_...) lets dark mode recolour the delta text.
    """
    tone = _delta_tone(kwargs.get("delta"), kwargs.get("delta_color", "normal"))
    digest = hashlib.md5(f"{label}|{value}|{kwargs.get('delta')}".encode("utf-8")).hexdigest()[:10]
    with target.container(border=True, key=f"mtone_{tone}_{digest}"):
        st.metric(label, value, **kwargs)
