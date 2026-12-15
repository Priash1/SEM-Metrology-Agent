"""Headless, calibrated figures for inspecting each stage of the measurement."""

from __future__ import annotations

from math import floor, log10
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from src.measurement.calibration import meters_to_nm, meters_to_um, pixels_to_meters

if TYPE_CHECKING:
    from src.detection import Detection
    from src.measurement import Measurement


_TITLES = {
    "measure_electrode_width": "Electrode width",
    "measure_pillar_diameter": "Pillar diameter",
    "measure_object_distance": "Pillar center-to-center distance",
}
_INK = "#162934"
_MUTED = "#49606D"
_TEAL = "#006F69"
_BOUNDARY = "#47F4DE"
_LINE = "#FFDC60"


def _dimension(meters: float) -> str:
    """Keep SI values until the final rounding for display."""
    if meters >= 1e-6:
        return f"{meters_to_um(meters):.4g} µm"
    return f"{meters_to_nm(meters):.4g} nm"


def _scale_bar(ax: Axes, width: int, pixel_size_m: float) -> None:
    """Choose a 1, 2 or 5 × power-of-ten scale spanning at most 20% of the image."""
    field_m = pixels_to_meters(width, pixel_size_m)
    maximum = field_m * 0.2
    step = 10.0 ** floor(log10(maximum))
    length = max(
        (factor * step for factor in (2, 5) if factor * step <= maximum), default=step
    )
    end = 0.045 + length / field_m
    ax.plot(
        [0.045, end],
        [0.064, 0.064],
        transform=ax.transAxes,
        color="white",
        lw=2.8,
        solid_capstyle="butt",
        path_effects=[patheffects.withStroke(linewidth=4.8, foreground=_INK)],
    )
    ax.text(
        end + 0.018,
        0.064,
        _dimension(length),
        transform=ax.transAxes,
        va="center",
        size=10,
        color="white",
        weight="bold",
        path_effects=[patheffects.withStroke(linewidth=2.4, foreground=_INK)],
    )


def _boundary(ax: Axes, contour: NDArray) -> None:
    """Close the OpenCV contour explicitly, preserving the original coordinates."""
    points = contour.reshape(-1, 2)
    closed = np.vstack((points, points[0]))
    ax.plot(
        *closed.T,
        color=_BOUNDARY,
        lw=1.1,
        path_effects=[patheffects.withStroke(linewidth=2.2, foreground=_INK)],
    )


def _annotate(ax: Axes, measurement: Measurement, label: str) -> None:
    """Show the selected boundaries and actual measurement endpoints."""
    for target in measurement.targets:
        _boundary(ax, target.contour)
    endpoints = np.array([measurement.start, measurement.end])
    ax.plot(
        *endpoints.T,
        color=_LINE,
        lw=1.8,
        marker="o",
        markersize=4.5,
        path_effects=[patheffects.withStroke(linewidth=3.4, foreground=_INK)],
    )
    # Offset perpendicular to the segment so a diagonal line stays unobstructed.
    # For a diameter, also clear the rim of the pillar.
    dx, dy = endpoints[1] - endpoints[0]
    normal = np.array([dy, -dx]) / measurement.pixels
    image_width = np.ptp(ax.get_xlim())
    offset = 0.10 * image_width if len(measurement.targets) > 1 else 0.07 * image_width
    if len(measurement.targets) == 1 and measurement.targets[0].kind == "pillar":
        offset = measurement.pixels / 2 + 0.045 * image_width
    to_axes = ax.transData + ax.transAxes.inverted()
    for sign in (1, -1):
        x, y = to_axes.transform(endpoints.mean(axis=0) + sign * normal * offset)
        if 0.11 < x < 0.89 and 0.055 < y < 0.945:
            break
    x, y = np.clip([x, y], [0.11, 0.055], [0.89, 0.945])
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=_LINE,
        size=11,
        weight="bold",
        bbox={"facecolor": _INK, "edgecolor": "none", "pad": 3.5},
    )


def save_visualization(
    path: Path,
    *,
    original: NDArray,
    processed: NDArray,
    detection: Detection,
    measurement: Measurement | None,
    pixel_size_m: float,
    task: str,
    focus: float,
    error: str | None = None,
) -> None:
    """Write a four-panel PNG without modifying the input arrays or opening a GUI.

    All panels share the frame's pixel grid. The raw display is linearly stretched
    for visibility, including for 16-bit acquisitions. Only the overlay is rounded.
    """
    height, width = original.shape
    if processed.shape != original.shape or detection.mask.shape != original.shape:
        raise ValueError("All panels must have the same image dimensions.")

    # Use inches for margins and text spacing, preserving the frame aspect ratio.
    panel_w = 5.45
    panel_h = min(panel_w * height / width, 7.0)
    fig_w, fig_h = 2 * panel_w + 0.95, 2 * panel_h + 2.15
    fig = Figure(figsize=(fig_w, fig_h), dpi=150, facecolor="#F5F8F9")
    canvas = FigureCanvasAgg(fig)
    left = 0.35 / fig_w
    title_y, info_y = 1 - 0.43 / fig_h, 1 - 0.78 / fig_h
    title = _TITLES.get(task, task.replace("_", " ").capitalize())
    fig.text(left, title_y, title, size=19, weight="bold", color=_INK, va="center")
    metadata = (
        f"{width} × {height} px    ·    {original.itemsize * 8}-bit grayscale    ·    "
        f"{_dimension(pixel_size_m)}/px    ·    Laplacian variance {focus:,.2f}"
    )
    fig.text(left, info_y, metadata, size=10, color=_MUTED, va="center")
    if measurement is not None:
        label = _dimension(pixels_to_meters(measurement.pixels, pixel_size_m))
        fig.text(
            1 - left,
            title_y,
            label,
            ha="right",
            va="center",
            size=19,
            weight="bold",
            color=_TEAL,
        )
        fig.text(
            1 - left,
            info_y,
            f"{measurement.pixels:.2f} px",
            ha="right",
            va="center",
            color=_MUTED,
            size=10,
        )
    else:
        fig.text(
            1 - left,
            title_y,
            "No measurement",
            ha="right",
            va="center",
            size=16,
            weight="bold",
            color="#A03B23",
        )

    panels = [
        ("Original SEM", original),
        ("Preprocessed", processed),
        ("Segmentation", detection.mask),
        ("Measurement overlay", original),
    ]
    axes = []
    for i, (name, image) in enumerate(panels):
        x = 0.35 + (i % 2) * (panel_w + 0.25)
        y = 0.32 + (1 - i // 2) * (panel_h + 0.53)
        ax = fig.add_axes([x / fig_w, y / fig_h, panel_w / fig_w, panel_h / fig_h])
        # Preserve the full 8-bit intensity scale for derived images, even blank masks.
        limits = (0, 255) if i in (1, 2) else (None, None)
        ax.imshow(
            image, cmap="gray", interpolation="nearest", vmin=limits[0], vmax=limits[1]
        )
        ax.set_axis_off()
        ax.set_autoscale_on(False)
        axes.append(ax)
        heading = (y + panel_h + 0.18) / fig_h
        fig.text(
            x / fig_w,
            heading,
            "ABCD"[i],
            color=_TEAL,
            weight="bold",
            size=11,
            va="center",
        )
        fig.text(
            (x + 0.26) / fig_w,
            heading,
            name,
            color=_INK,
            weight="bold",
            size=11,
            va="center",
        )

    _scale_bar(axes[0], width, pixel_size_m)
    for feature in detection.objects:
        _boundary(axes[2], feature.contour)
    if measurement is not None:
        _annotate(axes[3], measurement, label)
    else:
        axes[3].text(
            0.5,
            0.5,
            fill(error or "No valid target detected.", width=43),
            transform=axes[3].transAxes,
            ha="center",
            va="center",
            size=11,
            color="white",
            bbox={"facecolor": _INK, "edgecolor": "none", "pad": 8},
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(path)
