"""Shared Plotly chart builders with consistent semantic colours."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.core.glossary import feature_label, FEATURE_GROUPS, GROUP_COLORS

COLOR_ACTUAL = "#1F2937"
COLOR_ACTUAL_DARK = "#F1F5F9"
COLOR_FORECAST = "#2563EB"
COLOR_STOCK = "#F59E0B"
COLOR_LOST = "#DC2626"
COLOR_LEFTOVER = "#7C3AED"
COLOR_BASELINE = "#9CA3AF"
COLOR_POSITIVE = "#2563EB"
COLOR_NEGATIVE = "#DC2626"


def _is_dark() -> bool:
    try:
        return bool(st.session_state.get("dark_mode", False))
    except Exception:
        return False


def _actual_color() -> str:
    return COLOR_ACTUAL_DARK if _is_dark() else COLOR_ACTUAL


def _apply_layout(fig: go.Figure, title: str, yaxis_title: str = "", height: int = 400) -> go.Figure:
    dark = _is_dark()
    text_color = COLOR_ACTUAL_DARK if dark else COLOR_ACTUAL
    grid_color = "#1E293B" if dark else "#F1F5F9"
    zero_color = "#334155" if dark else "#E2E8F0"
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=text_color), x=0.0, xanchor="left"),
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text_color),
        height=height,
        margin=dict(l=16, r=16, t=64, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(color=text_color)),
        hovermode="x unified",
        yaxis=dict(title=yaxis_title, gridcolor=grid_color, zerolinecolor=zero_color,
                   tickfont=dict(color=text_color), linecolor=zero_color),
        xaxis=dict(showgrid=False, tickfont=dict(color=text_color), linecolor=zero_color),
    )
    if dark:
        fig.update_layout(
            hoverlabel=dict(bgcolor="#1F2937", bordercolor="#475569", font=dict(color=COLOR_ACTUAL_DARK)),
            modebar=dict(bgcolor="rgba(0,0,0,0)", color="#CBD5E1", activecolor=COLOR_ACTUAL_DARK),
        )
    return fig


def legend_below(fig: go.Figure) -> go.Figure:
    """Put the legend under the plot, so it cannot collide with the title on narrow columns."""
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0.0))
    fig.update_layout(margin=dict(b=72))
    return fig


def band_color() -> str:
    """Fill of holiday / event bands: pale amber on light, dark amber on dark."""
    return "#B45309" if _is_dark() else "#FEF3C7"


def band_opacity() -> float:
    return 0.35 if _is_dark() else 0.45


def daily_totals_chart(daily_df: pd.DataFrame, title: str) -> go.Figure:
    """Total actual sales vs total forecast over the test window."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["y"],
            name="Actual sales (y)",
            mode="lines",
            line=dict(color=_actual_color(), width=2.2),
            hovertemplate="%{y:,.0f} units<extra>Actual (y)</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["yhat"],
            name="Forecast (yhat)",
            mode="lines",
            line=dict(color=COLOR_FORECAST, width=2.0),
            hovertemplate="%{y:,.0f} units<extra>Forecast (yhat)</extra>",
        )
    )
    return _apply_layout(fig, title, yaxis_title="Total units")


def series_forecast_chart(
    df: pd.DataFrame,
    title: str,
    compare_col: str | None = None,
    compare_label: str | None = None,
    bin_days: int = 1,
) -> go.Figure:
    """Actual y, forecast yhat, stock q, plus optional promo / SNAP markers, holiday / event bands, and a comparison model.

    `bin_days` is the width of one row in days (1 daily, 7 weekly with W-SUN bins, so a band covers the whole week).
    Favorita marks `is_holiday`; M5 marks `event_day` (any event flag) as bands and `snap` days as markers.
    """
    fig = go.Figure()

    band_cols = [c for c in ("is_holiday", "event_day") if c in df.columns]
    for band_col in band_cols:
        flagged = df[df[band_col].fillna(0) > 0]["date"].unique()
        for dt in flagged:
            d0 = pd.Timestamp(dt) - pd.Timedelta(bin_days - 1, unit="D") - pd.Timedelta(12, unit="h")
            d1 = pd.Timestamp(dt) + pd.Timedelta(12, unit="h")
            fig.add_vrect(x0=d0, x1=d1, fillcolor=band_color(), opacity=band_opacity(), line_width=0, layer="below")

    decision_dates = (df["date"] - pd.Timedelta(14, unit="D")).dt.strftime("%a %d %b %Y")

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["y"],
            name="Actual sales (y)",
            mode="lines",
            line=dict(color=_actual_color(), width=2.2),
            customdata=decision_dates,
            hovertemplate="Actual: %{y:,.1f}<br>Decided on: %{customdata}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["yhat"],
            name="Forecast (yhat)",
            mode="lines",
            line=dict(color=COLOR_FORECAST, width=2.0),
            hovertemplate="Forecast: %{y:,.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["q"],
            name="Stock to hold (q)",
            mode="lines",
            line=dict(color=COLOR_STOCK, width=2.0, shape="hv"),
            hovertemplate="Stock q: %{y:,.1f}<extra></extra>",
        )
    )

    if compare_col and compare_col in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df[compare_col],
                name=compare_label or compare_col,
                mode="lines",
                line=dict(color=COLOR_BASELINE, width=1.6, dash="dot"),
                hovertemplate=f"{compare_label or compare_col}: %{{y:,.1f}}<extra></extra>",
            )
        )

    if "onpromotion" in df.columns:
        promo_df = df[df["onpromotion"].fillna(0) > 0]
        if not promo_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=promo_df["date"],
                    y=promo_df["y"],
                    name="Promotion day",
                    mode="markers",
                    marker=dict(color=COLOR_STOCK, size=6, symbol="circle-open", line=dict(width=1.5)),
                    customdata=promo_df["onpromotion"],
                    hovertemplate="Promo items: %{customdata:.0f}<extra>Promotion</extra>",
                )
            )

    if "snap" in df.columns:
        snap_df = df[df["snap"].fillna(0) > 0]
        if not snap_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=snap_df["date"],
                    y=snap_df["y"],
                    name="SNAP day" if bin_days == 1 else "Week with a SNAP day",
                    mode="markers",
                    marker=dict(color=COLOR_LEFTOVER, size=6, symbol="diamond-open", line=dict(width=1.5)),
                    hovertemplate="SNAP day<extra></extra>" if bin_days == 1 else "Week with a SNAP day<extra></extra>",
                )
            )
    if band_cols:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name="Holiday band" if "is_holiday" in band_cols else "Event day (shaded)",
                marker=dict(color="#B45309" if _is_dark() else "#FDE68A", size=10, symbol="square"),
                hoverinfo="skip",
            )
        )

    return _apply_layout(fig, title, yaxis_title="Units", height=430)


def series_error_bars_chart(df: pd.DataFrame, title: str) -> go.Figure:
    """Daily forecast error (y - yhat) bars."""
    err = df["y"] - df["yhat"]
    colors = [COLOR_LOST if v > 0 else COLOR_LEFTOVER for v in err]
    fig = go.Figure(
        go.Bar(
            x=df["date"],
            y=err,
            marker_color=colors,
            name="Error (y - yhat)",
            hovertemplate="Date: %{x|%a %d %b %Y}<br>y - yhat: %{y:+,.1f}<extra></extra>",
        )
    )
    return _apply_layout(fig, title, yaxis_title="y - yhat (units)", height=400)


def k_curve_chart(curves_df: pd.DataFrame, ratio: str, chosen_k: float, title: str) -> go.Figure:
    """Validation NSC against safety multiplier k, marking chosen k."""
    sub = curves_df[(curves_df["model"] == "xgb") & (curves_df["ratio"] == ratio)].sort_values("k")
    fig = go.Figure()
    if not sub.empty:
        fig.add_trace(
            go.Scatter(
                x=sub["k"],
                y=sub["nsc"],
                name="XGBoost (val)",
                mode="lines",
                line=dict(color=COLOR_FORECAST, width=2.5),
                hovertemplate="k = %{x:.2f}<br>Val NSC = %{y:.3f}<extra></extra>",
            )
        )
        y_at_k = float(np.interp(chosen_k, sub["k"], sub["nsc"]))
        fig.add_trace(
            go.Scatter(
                x=[chosen_k],
                y=[y_at_k],
                name=f"Chosen k = {chosen_k:.2f}",
                mode="markers",
                marker=dict(color=COLOR_STOCK, size=11, line=dict(color=_actual_color(), width=1.5)),
                hovertemplate="Chosen k = %{x:.2f}<br>Val NSC = %{y:.3f}<extra></extra>",
            )
        )
        fig.add_vline(x=1.0, line_dash="dash", line_color=COLOR_BASELINE, annotation_text="k = 1.00 (q = yhat)")
    return legend_below(_apply_layout(fig, title, yaxis_title="Validation NSC", height=380))


def policy_units_bar_chart(
    naive_lost: float,
    naive_left: float,
    policy_lost: float,
    policy_left: float,
    title: str,
    policy_label: str = "With safety factor",
) -> go.Figure:
    """Grouped bars comparing lost sales and leftover units for q = yhat vs the chosen policy."""
    fig = go.Figure()
    policies = ["Exactly the forecast", policy_label]
    fig.add_trace(
        go.Bar(
            name="Lost sales (y > q)",
            x=policies,
            y=[naive_lost, policy_lost],
            marker_color=COLOR_LOST,
            text=[f"{naive_lost:,.0f}", f"{policy_lost:,.0f}"],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Leftover stock (q > y)",
            x=policies,
            y=[naive_left, policy_left],
            marker_color=COLOR_LEFTOVER,
            text=[f"{naive_left:,.0f}", f"{policy_left:,.0f}"],
            textposition="auto",
        )
    )
    fig.update_layout(barmode="group")
    return legend_below(_apply_layout(fig, title, yaxis_title="Units", height=380))


def promo_sweep_chart(sweep_df: pd.DataFrame, current_promo: float, title: str) -> go.Figure:
    """Forecast yhat as promoted item count sweeps from 0 to series max."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df["promo"],
            y=sweep_df["yhat"],
            mode="lines",
            name="Model response (yhat)",
            line=dict(color=COLOR_FORECAST, width=2.4),
            hovertemplate="Promoted items: %{x:.0f}<br>Forecast yhat: %{y:,.1f}<extra></extra>",
        )
    )
    cur_y = float(np.interp(current_promo, sweep_df["promo"], sweep_df["yhat"]))
    fig.add_trace(
        go.Scatter(
            x=[current_promo],
            y=[cur_y],
            mode="markers",
            name="Selected day",
            marker=dict(color=COLOR_STOCK, size=10, line=dict(color=_actual_color(), width=1.5)),
        )
    )
    fig = _apply_layout(fig, title, yaxis_title="Forecast (yhat)", height=340)
    fig.update_xaxes(title_text="Items on promotion")
    return fig


def price_sweep_chart(sweep_df: pd.DataFrame, current_price: float, title: str) -> go.Figure:
    """Forecast yhat as sell_price sweeps from 0.5x to 1.5x of the day's price."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df["price"],
            y=sweep_df["yhat"],
            mode="lines",
            name="Model response (yhat)",
            line=dict(color=COLOR_FORECAST, width=2.4),
            customdata=sweep_df["multiple"],
            hovertemplate="Price: %{x:,.2f} (%{customdata:.2f}x)<br>Forecast yhat: %{y:,.1f}<extra></extra>",
        )
    )
    cur_y = float(np.interp(current_price, sweep_df["price"], sweep_df["yhat"]))
    fig.add_trace(
        go.Scatter(
            x=[current_price],
            y=[cur_y],
            mode="markers",
            name="Selected price",
            marker=dict(color=COLOR_STOCK, size=10, line=dict(color=_actual_color(), width=1.5)),
        )
    )
    fig = _apply_layout(fig, title, yaxis_title="Forecast (yhat)", height=340)
    fig.update_xaxes(title_text="Sell price")
    return fig


def waterfall_chart(base_value: float, contribs: pd.Series, final_pred: float, title: str, top_n: int = 10) -> go.Figure:
    """Waterfall from baseline prediction through top_n feature contributions to final yhat."""
    ordered = contribs.reindex(contribs.abs().sort_values(ascending=False).index)
    top = ordered.iloc[:top_n]
    other_sum = float(ordered.iloc[top_n:].sum()) if len(ordered) > top_n else 0.0

    labels = ["Baseline (average)"] + [feature_label(f) for f in top.index]
    raw = ["base value"] + list(top.index)
    measures = ["absolute"] + ["relative"] * len(top)
    values = [base_value] + [float(v) for v in top.values]
    if len(ordered) > top_n:
        labels.append("Other features")
        raw.append(f"{len(ordered) - top_n} features")
        measures.append("relative")
        values.append(other_sum)
    labels.append("Forecast (yhat)")
    raw.append("yhat")
    measures.append("total")
    values.append(final_pred)

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            connector=dict(line=dict(color="#475569" if _is_dark() else "#CBD5E1", width=1)),
            increasing=dict(marker=dict(color=COLOR_FORECAST)),
            decreasing=dict(marker=dict(color=COLOR_LOST)),
            totals=dict(marker=dict(color=_actual_color())),
            text=[f"{v:+,.1f}" if m == "relative" else f"{v:,.1f}" for v, m in zip(values, measures)],
            textposition="outside",
            customdata=raw,
            hovertemplate="%{x}<br>model input: %{customdata}<br>%{text} units<extra></extra>",
        )
    )
    fig = _apply_layout(fig, title, yaxis_title="Units", height=470)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickangle=-30)
    return fig


def importance_bar_chart(imp_df: pd.DataFrame, title: str) -> go.Figure:
    """Horizontal bar chart of feature importance coloured by feature group."""
    d = imp_df.sort_values("importance", ascending=True).copy()
    d["group"] = d["feature"].map(lambda f: FEATURE_GROUPS.get(f, "Other"))
    d["color"] = d["group"].map(lambda g: GROUP_COLORS.get(g, COLOR_BASELINE))
    d["label"] = d["feature"].map(feature_label)

    fig = go.Figure()
    for group_name, grp in d.groupby("group", sort=False):
        fig.add_trace(
            go.Bar(
                x=grp["importance"],
                y=grp["label"],
                orientation="h",
                name=group_name,
                marker_color=GROUP_COLORS.get(group_name, COLOR_BASELINE),
                customdata=grp["feature"],
                hovertemplate="%{y}<br>model input: %{customdata}<br>importance %{x:.4f}<extra>" + group_name + "</extra>",
            )
        )
    fig = _apply_layout(fig, title, yaxis_title="", height=max(380, 22 * len(d) + 80))
    fig.update_layout(barmode="stack", hovermode="closest")
    fig.update_yaxes(categoryorder="array", categoryarray=list(d["label"]))
    fig.update_xaxes(title_text="Feature importance")
    return fig


def _reference_line(fig: go.Figure, x: float, text: str) -> None:
    """Dashed vertical reference line with its label ABOVE the plot area, so it never covers bar labels."""
    fig.add_vline(x=x, line_dash="dash", line_color=_actual_color())
    fig.add_annotation(
        x=x, xref="x", y=1.0, yref="paper", yanchor="bottom", text=text, showarrow=False,
        font=dict(size=12, color=_actual_color()),
    )


def group_wape_chart(group_df: pd.DataFrame, overall_wape: float, title: str) -> go.Figure:
    """Sorted horizontal WAPE bars with an overall WAPE reference line (label above the plot)."""
    d = group_df.sort_values("WAPE", ascending=True)
    colors = [COLOR_STOCK if str(g) == "2017-04" else COLOR_FORECAST for g in d["group"]]
    fig = go.Figure(
        go.Bar(
            x=d["WAPE"] * 100.0,
            y=d["group"].astype(str),
            orientation="h",
            marker_color=colors,
            text=[f"{v * 100:.1f}%" for v in d["WAPE"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>WAPE: %{x:.1f}%<extra></extra>",
        )
    )
    _reference_line(fig, overall_wape * 100.0, f"Overall {overall_wape * 100:.1f}%")
    fig = _apply_layout(fig, title, yaxis_title="", height=max(360, 22 * len(d) + 110))
    x_max = float(max(d["WAPE"].max(), overall_wape)) * 100.0
    fig.update_xaxes(title_text="WAPE (%)", range=[0, x_max * 1.18])  # room for the outside labels
    fig.update_layout(margin=dict(l=16, r=48, t=88, b=24), hovermode="closest")
    return fig


def group_bias_chart(group_df: pd.DataFrame, title: str) -> go.Figure:
    """Horizontal bias bars (sum(yhat) / sum(y)) with the unbiased line at 1.00 (label above the plot)."""
    d = group_df.sort_values("WAPE", ascending=True)
    colors = [COLOR_FORECAST if b >= 1.0 else COLOR_LOST for b in d["bias"]]
    fig = go.Figure(
        go.Bar(
            x=d["bias"],
            y=d["group"].astype(str),
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}" for v in d["bias"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Bias (yhat/y): %{x:.2f}<extra></extra>",
        )
    )
    _reference_line(fig, 1.0, "Unbiased (1.00)")
    fig = _apply_layout(fig, title, yaxis_title="", height=max(360, 22 * len(d) + 110))
    x_max = float(max(d["bias"].max(), 1.0))
    fig.update_xaxes(title_text="Forecast / Actual ratio", range=[0, x_max * 1.18])
    fig.update_layout(margin=dict(l=16, r=48, t=88, b=24), hovermode="closest")
    return fig


def leaderboard_wape_chart(df: pd.DataFrame, title: str) -> go.Figure:
    """Sorted horizontal WAPE bars across all models and baselines."""
    d = df.sort_values("WAPE", ascending=False)
    colors = [COLOR_BASELINE if r["is_baseline"] else (COLOR_FORECAST if r["is_winner"] else "#60A5FA") for _, r in d.iterrows()]
    fig = go.Figure(
        go.Bar(
            x=d["WAPE"] * 100.0,
            y=d["model"],
            orientation="h",
            marker_color=colors,
            text=[f"{v * 100:.1f}%" for v in d["WAPE"]],
            textposition="outside",
        )
    )
    fig = _apply_layout(fig, title, yaxis_title="", height=max(340, 28 * len(d) + 80))
    fig.update_xaxes(title_text="Test WAPE (%)")
    return fig


def wape_vs_time_chart(df: pd.DataFrame, title: str, final_model: str = "xgb") -> go.Figure:
    """Scatter of test WAPE vs fit time in seconds."""
    sub = df.dropna(subset=["fit_s"]).copy()
    fig = go.Figure()
    for is_win, label, color in [(False, "Other models", "#60A5FA"), (True, f"Final model ({final_model})", COLOR_FORECAST)]:
        part = sub[sub["is_winner"] == is_win]
        if part.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=part["fit_s"],
                y=part["WAPE"] * 100.0,
                mode="markers+text",
                name=label,
                text=part["model"],
                textposition="top center",
                marker=dict(color=color, size=11 if not is_win else 14),
                hovertemplate="%{text}<br>Fit time: %{x:.1f}s<br>Test WAPE: %{y:.2f}%<extra></extra>",
            )
        )
    fig = _apply_layout(fig, title, yaxis_title="Test WAPE (%)", height=360)
    fig.update_xaxes(title_text="Fit time (seconds)")
    return fig
