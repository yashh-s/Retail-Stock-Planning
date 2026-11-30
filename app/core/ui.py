"""Shared UI helpers for consistent page layout, badges, and empty states."""
from __future__ import annotations

import streamlit as st

from app.core.data import dataset_available, dataset_badge
from app.core.glossary import HOW_TO_READ


def render_page_header(title: str, question: str, ds: str, ignores_series: bool = False) -> None:
    badge = dataset_badge(ds)
    st.markdown(f"## {title} &nbsp; `{badge}`")
    st.caption(question)
    if ignores_series:
        st.caption("Scope: all evaluated test series (ignores the sidebar store/product selection).")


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


def bordered_metric(target, label: str, value, **kwargs) -> None:
    """st.metric inside a bordered container (st.metric(border=True) needs a newer Streamlit).

    `target` is st or a column, e.g. bordered_metric(col1, "Label", "1.0").
    """
    with target.container(border=True):
        st.metric(label, value, **kwargs)
