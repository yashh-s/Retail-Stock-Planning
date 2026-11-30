"""Smoke test: every page x dataset runs without an exception (streamlit.testing.v1.AppTest).

Also checks the layout on every page (Dataset / Cost ratio / Dark mode in the header row, not the sidebar;
Random series in the sidebar only on the four series pages), and clicks "Random series" on the Forecast
explorer once per dataset and checks that series_id changed (and that the pickers show the new series).

Run from the repository root:  python -m app.tests.smoke_test [--dark]
--dark runs every page with Dark mode on (exercises the dark-only chart branches).
Exit code is 0 only if every cell is OK.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from streamlit.testing.v1 import AppTest

MAIN = ROOT / "app" / "streamlit_app.py"
TIMEOUT = 300  # seconds per run; the first run of each dataset loads ~0.5M-row parquet files

DATASETS = ["favorita", "m5"]
PAGES = {
    "Home": "app_pages/home.py",
    "Forecast explorer": "app_pages/explorer.py",
    "Stocking planner": "app_pages/planner.py",
    "What-if simulator": "app_pages/what_if.py",
    "Why this forecast": "app_pages/explain.py",
    "Where it goes wrong": "app_pages/errors.py",
    "Feature ablation": "app_pages/ablation.py",
    "Model leaderboard": "app_pages/leaderboard.py",
    "Method and rules": "app_pages/method.py",
}
SERIES_PAGES = {"Forecast explorer", "Stocking planner", "What-if simulator", "Why this forecast"}
HEADER_WIDGETS = [("radio", "dataset"), ("select_slider", "cost_ratio"), ("toggle", "dark_mode")]
PICKER_KEYS = {
    "favorita": [("sb_store_fav", "store_nbr"), ("sb_fam_fav", "family")],
    "m5": [("sb_store_m5", "store_id"), ("sb_cat_m5", "cat_id"), ("sb_item_m5", "item_id")],
}


DARK = "--dark" in sys.argv


def _new_app(ds: str) -> AppTest:
    at = AppTest.from_file(str(MAIN), default_timeout=TIMEOUT)
    at.session_state["dataset"] = ds
    if DARK:
        at.session_state["dark_mode"] = True
    return at


def _errors(at: AppTest) -> list[str]:
    return [str(getattr(e, "value", None) or getattr(e, "message", e)) for e in at.exception]


def _goto(at: AppTest, rel: str) -> None:
    try:
        at.switch_page(rel)
    except Exception:
        at.switch_page(str(MAIN.parent / rel))
    at.run()


def _keys(elements) -> set:
    return {getattr(e, "key", None) for e in elements}


def _layout_problem(at: AppTest, title: str) -> str:
    """'' if the header widgets are in the main area (not the sidebar) and Random series shows only on series pages."""
    for kind, key in HEADER_WIDGETS:
        if key not in _keys(getattr(at.main, kind)):
            return f"header {kind} {key!r} not found in the main area"
        if key in _keys(getattr(at.sidebar, kind)):
            return f"{kind} {key!r} is still in the sidebar"
    has_random = any(b.label == "Random series" for b in at.sidebar.button)
    if title in SERIES_PAGES and not has_random:
        return "Random series button missing on a series page"
    if title not in SERIES_PAGES and has_random:
        return "Random series button shown on a non-series page"
    return ""


AUDIT_COLUMNS = ["Input column", "Type", "Justification"]
AUDIT_TYPES = {"known-in-advance", "outcome-like", "static"}


def _audit_problem(at: AppTest) -> str:
    """'' if the Method page shows a non-empty column audit with the expected columns and types."""
    for df_el in at.dataframe:
        df = df_el.value
        if list(df.columns) == AUDIT_COLUMNS:
            if df.empty:
                return "column audit table is empty"
            bad = set(df["Type"]) - AUDIT_TYPES
            return f"column audit has unexpected types: {sorted(bad)}" if bad else ""
    return "column audit table not found"


def run_page(ds: str, title: str, rel: str) -> str:
    """Return '' when the page ran cleanly with the expected layout, else a short error text."""
    try:
        at = _new_app(ds)
        at.run()
        if errs := _errors(at):
            return f"sidebar/home: {errs[0][:160]}"
        if rel != PAGES["Home"]:
            _goto(at, rel)
            if errs := _errors(at):
                return errs[0][:160]
        if at.session_state["dataset"] != ds:
            return f"page ran for dataset {at.session_state['dataset']!r}, expected {ds!r}"
        if not at.session_state["series_id"]:
            return "series_id is empty"
        if title == "Method and rules" and (problem := _audit_problem(at)):
            return problem
        return _layout_problem(at, title)
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc)[:160]}"


def check_random(ds: str) -> str:
    """On the Forecast explorer, click Random series (up to 5 times, a draw can repeat the current series);
    return '' on success."""
    try:
        at = _new_app(ds)
        at.run()
        if errs := _errors(at):
            return errs[0][:160]
        _goto(at, PAGES["Forecast explorer"])  # Random series is only shown on the series pages
        if errs := _errors(at):
            return errs[0][:160]
        before = at.session_state["series_id"]
        meta = pd.read_csv(ROOT / "final_models" / ds / "series_meta.csv", dtype=str).set_index("series_id")
        for _ in range(5):
            btn = [b for b in at.sidebar.button if b.label == "Random series"]
            if not btn:
                return "Random series button not found"
            btn[0].click()
            at.run()
            if errs := _errors(at):
                return errs[0][:160]
            after = at.session_state["series_id"]
            if after != before:
                row = meta.loc[after]
                for key, col in PICKER_KEYS[ds]:
                    if at.session_state[key] != row[col]:
                        return f"series_id {after} but {key} = {at.session_state[key]!r} (expected {row[col]!r})"
                return ""
        return f"series_id stayed {before!r} after 5 clicks"
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc)[:160]}"


def main() -> int:
    results: dict[str, dict[str, str]] = {p: {} for p in PAGES}
    details: list[str] = []
    for ds in DATASETS:
        for title, rel in PAGES.items():
            t0 = time.time()
            err = run_page(ds, title, rel)
            results[title][ds] = "OK" if not err else "ERROR"
            if err:
                details.append(f"[{ds}] {title}: {err}")
            print(f"  {ds:9s} {title:22s} {'OK' if not err else 'ERROR'}  ({time.time() - t0:.1f}s)", flush=True)

    random_res = {}
    for ds in DATASETS:
        err = check_random(ds)
        random_res[ds] = "OK" if not err else "ERROR"
        if err:
            details.append(f"[{ds}] Random series: {err}")
    results["Random series (click on Explorer)"] = random_res

    table = pd.DataFrame(results).T[DATASETS]
    table.index.name = "page \\ dataset"
    print("\n" + table.to_string())
    if details:
        print("\nErrors:")
        for line in details:
            print(" -", line)
    bad = int((table == "ERROR").sum().sum())
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} ERROR(S)'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
