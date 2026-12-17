"""Offline evidence figures for a periodic-structure analysis of one SEM frame."""

from math import dist
from pathlib import Path
from textwrap import fill

import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import StrMethodFormatter

from src.measurement.calibration import pixels_to_meters
from src.utils.visualization import _dimension, _scale_bar

_INK, _MUTED, _TEAL, _RUST = "#172D39", "#47616F", "#006D67", "#A33F26"
_GOLD, _CYAN = "#FFDC60", "#55FFED"
_METHODS = {"intensity": _TEAL, "gradient": "#415CB2", "contour": "#A54F14"}
_HALO = [patheffects.withStroke(linewidth=3.4, foreground="#10232F")]


def _figure(title: str, subtitle: str, height: float = 8.3) -> Figure:
    """Keep typography and margins consistent across the three PNGs."""
    fig = Figure(figsize=(12, height), dpi=160, facecolor="#F5F8F9")
    fig.text(0.04, 1 - 0.43 / height, title, size=19, weight="bold", color=_INK, va="center")
    fig.text(0.04, 1 - 0.81 / height, subtitle, size=10.5, color=_MUTED, va="center")
    return fig


def _frame(
    ax: Axes, image: np.ndarray, box: tuple, limits: np.ndarray,
) -> None:
    """Preserve native pixel coordinates, even when viewing only the selected crop."""
    x, y, width, height = box
    ax.imshow(image, cmap="gray", interpolation="nearest", vmin=limits[0], vmax=limits[1])
    # Pixel centers have integer coordinates. The crop ends at the outer pixel edges.
    ax.set_xlim(x - 0.5, x + width - 0.5)
    ax.set_ylim(y + height - 0.5, y - 0.5)
    ax.set_xlabel("Image x (px)", color=_MUTED)
    ax.set_ylabel("Image y (px)", color=_MUTED)
    ax.tick_params(colors=_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _overview(image: np.ndarray, pixel: float, regions: list[dict], limits: np.ndarray) -> Figure:
    """Show every candidate on the frame and identify the selected search window."""
    h, w = image.shape
    fig = _figure(
        "Periodic regions in the SEM image",
        f"{w} × {h} px    ·    {_dimension(pixel)}/px    ·    "
        "Display contrast stretched from the 0.5th to 99.5th percentiles",
    )
    ax = fig.add_axes([0.075, 0.105, 0.70, 0.745])
    _frame(ax, image, (0, 0, w, h), limits)
    for rank, region in reversed(list(enumerate(regions, 1))):
        x, y, width, height = region["box"]
        color = _CYAN if rank == 1 else _GOLD
        ax.add_patch(Rectangle(
            (x - 0.5, y - 0.5), width, height, fill=False, edgecolor=color,
            lw=2 if rank == 1 else 1.25, ls="-" if rank == 1 else "--",
            path_effects=_HALO,
        ))
        ax.annotate(
            f"R{rank}", (x, y), xytext=(3, -4), textcoords="offset points", va="top",
            color=_INK, size=9, weight="bold", bbox={"fc": color, "ec": "none", "pad": 2},
        )
    _scale_bar(ax, w, pixel)
    if not regions:
        fig.text(0.795, 0.81, "No periodic region\ndetected", size=13, color=_RUST, weight="bold")
        return fig

    top = regions[0]
    x, y, width, height = top["box"]
    fig.text(0.80, 0.82, "R1   Selected region", color=_TEAL, size=12, weight="bold")
    rows = [
        ("Origin (x, y)", f"{x}, {y} px"),
        ("Region size", f"{width} × {height} px"),
        ("Band direction", f"{top['angle_deg']:.1f}°"),
        ("Search period", f"{top['period_px']:.2f} px"),
    ]
    for i, (name, value) in enumerate(rows):
        y_pos = 0.748 - i * 0.105
        fig.text(0.80, y_pos, name, size=10, color=_MUTED)
        fig.text(0.80, y_pos - 0.043, value, size=13, color=_INK, weight="bold")
    fig.text(0.80, 0.30, f"Candidate regions   {len(regions)}", color=_INK, weight="bold", size=10)
    fig.text(
        0.80, 0.26, "Angles run clockwise from\nthe image x-axis.\n\nThe search period guides\nregion selection. See the\nprofile plot for accepted\nand rejected estimates.",
        color=_MUTED, size=9.5, va="top", linespacing=1.35,
    )
    return fig


def _profile_path(ax: Axes, profile: dict, index: int, selected: bool) -> None:
    """Map edge distances along the profile back into the original image plane."""
    start, end = np.asarray(profile["start"]), np.asarray(profile["end"])
    direction = (end - start) / dist(start, end)
    color = _GOLD if selected else _CYAN
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "white",
                    "shrinkA": 0, "shrinkB": 0, "path_effects": _HALO},
    )
    for pair in profile["edges"].get("intensity", []):
        points = start + np.asarray(pair)[:, None] * direction
        ax.plot(*points.T, color=color, marker="o", markersize=3.4, lw=1.7,
                path_effects=_HALO, zorder=4)
    ax.text(*start, f"P{index + 1}", color=_INK, ha="center", va="center",
            size=8, weight="bold", bbox={"fc": color, "ec": "none", "pad": 1.6}, zorder=5)


def _roi(image: np.ndarray, pixel: float, analysis: dict, limits: np.ndarray) -> Figure:
    """Compare the unmarked image crop with its profile and candidate-edge overlay."""
    profiles = analysis["profiles"]
    if not analysis["regions"]:
        return _figure("No region selected", "The search did not identify a periodic region.", 1.4)
    box = analysis["regions"][0]["box"]
    _, _, w, h = box
    sample = len(profiles) // 2
    caption = (
        f"{len(profiles)} profiles    ·    P{sample + 1} is shown in gold    ·    "
        "Dots mark candidate intensity edges. Arrows show the sampling direction."
        if profiles else "No profile was available for this region."
    )
    height = float(np.clip(4.85 * h / w, 3.2, 7.0)) + 2.45
    fig = _figure("Selected region and sampling paths", caption, height)
    for i, title in enumerate(("Original crop", "Profile paths and tentative bands")):
        ax = fig.add_axes([0.075 + 0.49 * i, 0.72 / height, 0.40, 1 - 2.25 / height])
        _frame(ax, image, box, limits)
        ax.set_title(title, loc="left", size=12, weight="bold", pad=10, color=_INK)
        if i == 0:
            _scale_bar(ax, w, pixel)
        else:
            for index, profile in enumerate(profiles):
                _profile_path(ax, profile, index, selected=index == sample)
    return fig


def _decisions(fig: Figure, analysis: dict) -> None:
    """Separate the per-method diagnostic estimates from accepted physical results."""
    left = [0.04, 0.13, 0.235, 0.34, 0.445, 0.645]
    columns = ["Metric", "Intensity", "Gradient", "Contour", "Decision", "Result or rejection reason"]
    for x, name in zip(left, columns):
        fig.text(x, 0.238, name, size=10, color=_MUTED, weight="bold")
    for i, metric in enumerate(("width", "gap", "pitch")):
        y = 0.193 - 0.066 * i
        fig.text(left[0], y, metric.capitalize(), size=10, color=_INK, weight="bold")
        for x, method in zip(left[1:], _METHODS):
            estimate = analysis["methods"].get(method, {}).get(metric)
            value = "—" if estimate is None else f"{estimate:.2f} px"
            fig.text(x, y, value, size=10, color=_INK)
        value = analysis["measurements"].get(metric)
        accepted = value is not None
        fig.text(left[4], y, "Accepted" if accepted else "Rejected",
                 size=10, weight="bold", color=_TEAL if accepted else _RUST)
        if accepted:
            result = f"{value:.2f} px   ·   {_dimension(pixels_to_meters(value, analysis['pixel_size_m']))}"
        else:
            result = fill(analysis["reasons"].get(metric) or "No valid estimate.", width=43)
        fig.text(left[5], y, result, size=9.5, color=_INK, va="baseline", linespacing=1.1)


def _profiles(pixel: float, analysis: dict) -> Figure:
    """Plot one trace in raw signal units with aligned subpixel edge intervals."""
    profiles = analysis["profiles"]
    sample = len(profiles) // 2
    fig = _figure(
        f"P{sample + 1}   Intensity profile and edge estimates" if profiles else "No usable profiles",
        f"{_dimension(pixel)}/px    ·    The method estimates below are diagnostic. "
        "Decisions use all available profiles.",
        height=9.5,
    )
    _decisions(fig, {**analysis, "pixel_size_m": pixel})
    if not profiles:
        return fig
    profile = profiles[sample]
    length = dist(profile["start"], profile["end"])
    signal = np.asarray(profile["values"])
    positions = np.linspace(0, length, len(signal))
    ax = fig.add_axes([0.105, 0.515, 0.85, 0.29])
    ax.plot(positions, signal, color=_INK, lw=1.35)
    for a, b in profile["edges"].get("intensity", []):
        ax.axvspan(a, b, color=_TEAL, alpha=0.11, lw=0)
        ax.plot([a, b], np.interp([a, b], positions, signal), "o", markersize=5,
                color=_TEAL, markerfacecolor="white", markeredgewidth=1.4)
    ax.set_xlim(0, length)
    ax.set_ylabel("Mean intensity (raw counts)", color=_INK)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="x", labelbottom=False, bottom=False)
    ax.grid(axis="y", color="#C6D5DC", alpha=0.6)
    unit, scale = ("µm", pixel * 1e6) if length * pixel >= 1e-6 else ("nm", pixel * 1e9)
    physical = ax.secondary_xaxis("top", functions=(lambda x: x * scale, lambda x: x / scale))
    physical.set_xlabel(f"Distance from profile start ({unit})", labelpad=7, color=_INK)
    physical.tick_params(colors=_MUTED, labelsize=9)
    bands = fig.add_axes([0.105, 0.385, 0.85, 0.115], sharex=ax)
    for i, (method, color) in enumerate(_METHODS.items()):
        for a, b in profile["edges"].get(method, []):
            bands.plot([a, b], [i, i], color=color, lw=2, marker="|", ms=11, mew=1.7)
    bands.set_ylim(2.5, -0.5)
    bands.set_yticks(range(3), [name.capitalize() for name in _METHODS])
    bands.set_xlabel("Distance from profile start (px)", color=_INK)
    for axis in (ax, bands):
        axis.tick_params(colors=_MUTED, labelsize=9)
        axis.grid(axis="x", color="#CFDBE1", alpha=0.7)
        for spine in axis.spines.values():
            spine.set_color("#CFDBE1")
    return fig


def save_periodic_plots(
    directory: Path, image: np.ndarray, pixel_size_m: float, analysis: dict,
) -> None:
    """Render the supplied detections without recalculating edges or accepting results."""
    directory.mkdir(parents=True, exist_ok=True)
    limits = np.percentile(image, [0.5, 99.5])
    figures = {
        "overview": _overview(image, pixel_size_m, analysis["regions"], limits),
        "roi": _roi(image, pixel_size_m, analysis, limits),
        "profiles": _profiles(pixel_size_m, analysis),
    }
    for name, figure in figures.items():
        FigureCanvasAgg(figure).print_png(directory / f"{name}.png")
