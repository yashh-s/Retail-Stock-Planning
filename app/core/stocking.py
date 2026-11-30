"""Stocking policy math: tau, k interpolation, q, coverage, and pipeline metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.data_prep import metrics

# Ratios in the validation k table (used for k interpolation limits and messages)
RATIO_OPTIONS = ["1:1", "2:1", "3:1", "5:1", "9:1", "19:1"]
# Ratios offered by the header slider: the ones the report and the quantile models cover
SLIDER_RATIOS = ["1:1", "3:1", "9:1"]
DEFAULT_RATIO = "3:1"


def parse_ratio(ratio_label: str) -> tuple[float, float]:
    """Parse '3:1' -> (3.0, 1.0)."""
    left, right = ratio_label.split(":")
    return float(left), float(right)


def compute_tau(c_u: float, c_o: float) -> float:
    """Critical fractile tau = c_u / (c_u + c_o)."""
    total = float(c_u) + float(c_o)
    if total <= 0:
        return 0.5
    return float(c_u) / total


def interpolate_k(
    k_table: pd.DataFrame,
    c_u: float,
    c_o: float,
    model: str = "xgb",
) -> tuple[float, float, str | None]:
    """Linearly interpolate k(tau) from validation k_table for `model`.

    Returns (k, tau, warning_msg). Ratios outside [1:1, 19:1] are capped with a warning.
    """
    tau = compute_tau(c_u, c_o)
    sub = k_table[k_table["model"] == model].sort_values("tau")
    if sub.empty:
        return 1.0, tau, f"No k_table entries for model '{model}'; defaulting k = 1.00."

    taus = sub["tau"].to_numpy(dtype=float)
    ks = sub["k"].to_numpy(dtype=float)
    warning = None
    if tau > taus.max():
        warning = (
            f"Cost ratio exceeds {RATIO_OPTIONS[-1]} (tau = {tau:.3f} > {taus.max():.2f}); "
            f"k is capped at {ks[-1]:.2f}."
        )
        return float(ks[-1]), tau, warning
    if tau < taus.min():
        warning = (
            f"Cost ratio is below {RATIO_OPTIONS[0]} (tau = {tau:.3f} < {taus.min():.2f}); "
            f"k is capped at {ks[0]:.2f}."
        )
        return float(ks[0]), tau, warning

    k_val = float(np.interp(tau, taus, ks))
    return k_val, tau, None


def stocking_summary(
    y: np.ndarray,
    yhat: np.ndarray,
    q: np.ndarray,
    c_u: float,
    c_o: float,
) -> dict[str, float]:
    """Compute stocking metrics using pipeline.data_prep.metrics."""
    y_arr = np.asarray(y, dtype=float)
    yhat_arr = np.asarray(yhat, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    total_y = float(y_arr.sum())

    lost_units = float(np.clip(y_arr - q_arr, 0.0, None).sum())
    leftover_units = float(np.clip(q_arr - y_arr, 0.0, None).sum())
    days_short = int(np.sum(y_arr > q_arr))
    days_leftover = int(np.sum(q_arr > y_arr))
    coverage = float(np.mean(y_arr <= q_arr)) if len(y_arr) else 0.0
    nsc_val = float(metrics.nsc(y_arr, q_arr, c_u=c_u, c_o=c_o)) if total_y > 0 else 0.0
    wape_val = float(metrics.wape(y_arr, yhat_arr)) if total_y > 0 else 0.0

    return {
        "nsc": nsc_val,
        "wape": wape_val,
        "lost_units": lost_units,
        "leftover_units": leftover_units,
        "days_short": days_short,
        "days_leftover": days_leftover,
        "coverage": coverage,
        "total_y": total_y,
    }
