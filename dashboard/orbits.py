"""Approximate classical-orbit geometry for the read-only dashboard."""
from __future__ import annotations

from math import cos, pi, sin, sqrt
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

EARTH_RADIUS_KM = 6371.0
EARTH_MU_KM3_S2 = 398600.4418
ORBIT_POINTS = 160
EARTH_TEXTURE_PATH = Path(__file__).with_name("assets") / "earth_texture.png"


def semi_major_axis_km(mean_motion_rev_day: float, mu: float = EARTH_MU_KM3_S2) -> float:
    """Return semi-major axis from mean motion in revolutions per day."""
    if not np.isfinite(mean_motion_rev_day) or mean_motion_rev_day <= 0:
        raise ValueError("Mean motion must be positive and finite")
    mean_motion_rad_s = mean_motion_rev_day * 2 * pi / 86400
    return float((mu / mean_motion_rad_s**2) ** (1 / 3))


def orbit_coordinates(
    mean_motion_rev_day: float,
    eccentricity: float,
    inclination_deg: float,
    raan_deg: float,
    arg_perigee_deg: float,
    points: int = ORBIT_POINTS,
) -> tuple[np.ndarray, float]:
    """Generate an Earth-centered inertial orbit from mean orbital elements.

    The point parameter is mean anomaly. Kepler's equation is solved with a
    bounded Newton iteration, then the perifocal coordinates are rotated by
    RAAN, inclination, and argument of perigee.
    """
    values = np.asarray(
        [mean_motion_rev_day, eccentricity, inclination_deg, raan_deg, arg_perigee_deg],
        dtype=float,
    )
    if not np.all(np.isfinite(values)) or not 0 <= eccentricity < 1:
        raise ValueError("Orbital elements are missing or outside the supported elliptic range")
    if points < 16:
        raise ValueError("At least 16 orbit points are required")
    axis = semi_major_axis_km(mean_motion_rev_day)
    mean_anomaly = np.linspace(0, 2 * pi, points)
    eccentric_anomaly = mean_anomaly.copy()
    for _ in range(12):
        eccentric_anomaly -= (
            eccentric_anomaly - eccentricity * np.sin(eccentric_anomaly) - mean_anomaly
        ) / (1 - eccentricity * np.cos(eccentric_anomaly))
    x = axis * (np.cos(eccentric_anomaly) - eccentricity)
    y = axis * sqrt(1 - eccentricity**2) * np.sin(eccentric_anomaly)

    inclination = np.deg2rad(inclination_deg)
    raan = np.deg2rad(raan_deg)
    arg_perigee = np.deg2rad(arg_perigee_deg)
    cos_o, sin_o = cos(raan), sin(raan)
    cos_i, sin_i = cos(inclination), sin(inclination)
    cos_w, sin_w = cos(arg_perigee), sin(arg_perigee)
    rotation = np.array(
        [
            [cos_o * cos_w - sin_o * sin_w * cos_i, -cos_o * sin_w - sin_o * cos_w * cos_i, sin_o * sin_i],
            [sin_o * cos_w + cos_o * sin_w * cos_i, -sin_o * sin_w + cos_o * cos_w * cos_i, -cos_o * sin_i],
            [sin_w * sin_i, cos_w * sin_i, cos_i],
        ]
    )
    coordinates = rotation @ np.vstack((x, y, np.zeros_like(x)))
    return coordinates, axis


def _earth_mesh(radius: float = EARTH_RADIUS_KM, points: int = 48) -> tuple[np.ndarray, ...]:
    latitude = np.linspace(-pi / 2, pi / 2, points)
    longitude = np.linspace(-pi, pi, points * 2)
    x = radius * np.outer(np.cos(latitude), np.cos(longitude))
    y = radius * np.outer(np.cos(latitude), np.sin(longitude))
    z = radius * np.outer(np.sin(latitude), np.ones_like(longitude))
    return latitude, longitude, x, y, z


@lru_cache(maxsize=1)
def _earth_texture_palette() -> tuple[np.ndarray, list[list[float | str]]]:
    """Load and quantize the bundled NASA equirectangular Earth texture once."""
    if not EARTH_TEXTURE_PATH.is_file():
        raise FileNotFoundError(f"Local Earth texture is missing: {EARTH_TEXTURE_PATH}")
    image = Image.open(EARTH_TEXTURE_PATH).convert("RGB").resize((256, 128), Image.Resampling.BILINEAR)
    quantized = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    palette = np.asarray(quantized)
    colors = quantized.getpalette()[: 256 * 3]
    colorscale = [
        [index / 255, f"rgb({colors[index * 3]}, {colors[index * 3 + 1]}, {colors[index * 3 + 2]})"]
        for index in range(256)
    ]
    return palette, colorscale


def _earth_texture(latitude: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, list[list[float | str]]]:
    """Sample the local equirectangular texture onto the spherical mesh."""
    palette, colorscale = _earth_texture_palette()
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    x = np.clip(np.rint((lon + pi) / (2 * pi) * 255).astype(int), 0, 255)
    y = np.clip(np.rint((pi / 2 - lat) / pi * 127).astype(int), 0, 127)
    return palette[y, x], colorscale


def earth_traces() -> list[go.Surface]:
    """Return a locally textured Earth, atmosphere, and cloud shell."""
    latitude, longitude, x, y, z = _earth_mesh()
    texture, colorscale = _earth_texture(latitude, longitude)
    earth = go.Surface(
        x=x,
        y=y,
        z=z,
        surfacecolor=texture,
        colorscale=colorscale,
        cmin=0,
        cmax=255,
        showscale=False,
        hoverinfo="skip",
        showlegend=False,
        name="Earth surface",
        lighting={"ambient": 0.25, "diffuse": 0.92, "specular": 0.3, "roughness": 0.7},
    )
    cloud_pattern = (
        0.5
        + 0.5 * np.sin(7 * longitude[None, :] + 2.3 * latitude[:, None])
    ) * np.cos(3 * latitude[:, None]) ** 2
    clouds = go.Surface(
        x=x * 1.012,
        y=y * 1.012,
        z=z * 1.012,
        surfacecolor=cloud_pattern,
        colorscale=[[0, "rgba(255,255,255,0)"], [0.52, "rgba(255,255,255,0)"], [1, "#e8fbff"]],
        cmin=0,
        cmax=1,
        opacity=0.16,
        showscale=False,
        hoverinfo="skip",
        showlegend=False,
        name="Cloud layer",
        lighting={"ambient": 0.5, "diffuse": 0.5},
    )
    atmosphere = go.Surface(
        x=x * 1.045,
        y=y * 1.045,
        z=z * 1.045,
        surfacecolor=np.ones_like(x),
        colorscale=[[0, "#2ee6ff"], [1, "#2ee6ff"]],
        opacity=0.07,
        showscale=False,
        hoverinfo="skip",
        showlegend=False,
        name="Atmosphere",
    )
    return [earth, clouds, atmosphere]


def earth_trace() -> go.Surface:
    """Compatibility helper returning the primary Earth surface."""
    return earth_traces()[0]


def orbital_figure(objects: pd.DataFrame) -> go.Figure:
    """Build the interactive Earth and approximate orbit figure."""
    figure = go.Figure()
    for trace in earth_traces():
        figure.add_trace(trace)
    palette = ["#20e3ff", "#ffcb6b"]
    for index, row in objects.reset_index(drop=True).iterrows():
        try:
            get = lambda name: row.get(name, row.get(f"average_{name}"))
            coordinates, axis = orbit_coordinates(
                get("mean_motion"),
                get("eccentricity"),
                get("inclination"),
                get("raan"),
                get("arg_perigee"),
            )
        except (KeyError, TypeError, ValueError):
            continue
        label = f"NORAD {int(row['norad_id'])}"
        color = palette[index % len(palette)]
        figure.add_trace(
            go.Scatter3d(
                x=coordinates[0],
                y=coordinates[1],
                z=coordinates[2],
                mode="lines",
                line={"color": color, "width": 6},
                name=label,
                hovertemplate=f"{label}<br>Semi-major axis: {axis:,.1f} km<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=coordinates[0],
                y=coordinates[1],
                z=coordinates[2],
                mode="lines",
                line={"color": color, "width": 14},
                opacity=0.12,
                name=f"{label} glow",
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=[coordinates[0, 0]],
                y=[coordinates[1, 0]],
                z=[coordinates[2, 0]],
                mode="markers",
                marker={"color": color, "size": 8, "symbol": "diamond", "line": {"color": "#ffffff", "width": 1}},
                name=f"{label} marker",
                hovertemplate=f"{label}<br>Approximate reference point<extra></extra>",
                showlegend=False,
            )
        )
    figure.update_layout(
        height=610,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="#050b18",
        plot_bgcolor="#050b18",
        font={"color": "#c8e8f4"},
        legend={"bgcolor": "rgba(5,11,24,0.82)", "bordercolor": "#16415b", "borderwidth": 1, "font": {"size": 11}},
        scene={
            "aspectmode": "cube",
            "bgcolor": "#050b18",
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
            "camera": {"eye": {"x": 1.18, "y": 1.18, "z": 0.82}, "center": {"x": 0, "y": 0, "z": 0}},
        },
        uirevision="spaceguard-orbital-view",
    )
    return figure
