"""Reusable Plotly charts for compact, audited SpaceGuard summaries."""
from __future__ import annotations


import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PARAMETER_LABELS = {
    "mean_motion": ("Mean motion", "revolutions/day"),
    "inclination": ("Inclination", "degrees"),
    "eccentricity": ("Eccentricity", "unitless"),
    "raan": ("Right ascension of ascending node (RAAN)", "degrees"),
    "arg_perigee": ("Argument of perigee", "degrees"),
    "mean_anomaly": ("Mean anomaly", "degrees"),
    "altitude_km": ("Derived altitude", "km"),
}


def histogram_chart(frame: pd.DataFrame, parameter: str) -> go.Figure:
    label, unit = PARAMETER_LABELS[parameter]
    data = frame.copy()
    data["bin_midpoint"] = (data["bin_start"] + data["bin_end"]) / 2
    fig = px.bar(
        data,
        x="bin_midpoint",
        y="record_count",
        title=f"{label} distribution",
        labels={"bin_midpoint": f"{label} ({unit})", "record_count": "Observation count"},
    )
    fig.update_traces(customdata=data[["bin_start", "bin_end"]], hovertemplate="Bin %{customdata[0]:.4g}–%{customdata[1]:.4g}<br>Observations %{y:,}<extra></extra>")
    fig.update_layout(margin={"l": 15, "r": 15, "t": 50, "b": 15}, height=340, showlegend=False)
    return fig


def daily_count_chart(frame: pd.DataFrame, date_col: str, count_col: str, title: str, y_title: str) -> go.Figure:
    fig = px.line(frame, x=date_col, y=count_col, title=title, markers=False)
    fig.update_layout(xaxis_title="Date", yaxis_title=y_title, margin={"l": 15, "r": 15, "t": 50, "b": 15}, height=380)
    return fig


def workload_chart(
    frame: pd.DataFrame,
    pair_budget: int,
    value_column: str = "observation_pair_upper_bound",
    title: str = "Phase 10 daily workload upper bounds",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frame["window_id"], y=frame[value_column],
        mode="lines", name="Observation-pair upper bound",
        hovertemplate="%{x}<br>Upper bound: %{y:,}<extra></extra>",
    ))
    fig.add_hline(y=pair_budget, line_dash="dash", line_color="#b54708", annotation_text=f"Budget: {pair_budget:,}")
    fig.update_layout(
        title=title,
        xaxis_title="Core date", yaxis_title="Block-compatible observation-pair upper bound (rows)",
        margin={"l": 20, "r": 20, "t": 55, "b": 20}, height=430,
    )
    return fig


def pair_frequency_chart(frame: pd.DataFrame) -> go.Figure:
    data = frame[frame["row_type"] == "pair_frequency_distribution"].copy()
    data["pair_frequency"] = pd.to_numeric(data["pair_frequency"])
    data["unique_object_pair_count"] = pd.to_numeric(data["unique_object_pair_count"])
    return px.bar(
        data, x="pair_frequency", y="unique_object_pair_count",
        title="Unique NORAD object pairs by pilot observation-pair frequency",
        labels={"pair_frequency": "Supporting observation-pair rows", "unique_object_pair_count": "Unique NORAD object-pair count"},
        log_y=True,
    ).update_layout(margin={"l": 15, "r": 15, "t": 55, "b": 15}, height=380)

