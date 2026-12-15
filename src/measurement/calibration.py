"""Convert lengths using the calibration of the actual acquired frame."""

from math import isfinite
from numbers import Real


def _length(value: float, name: str = "Length") -> float:
    """Validate a non-negative distance before converting its units."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite, non-negative number.")
    return float(value)


def pixels_to_meters(pixels: float, pixel_size_m: float) -> float:
    """Convert pixels to metres at a positive, isotropic scale in metres/pixel."""
    pitch = _length(pixel_size_m, "Pixel size")
    if pitch == 0:
        raise ValueError("Pixel size must be positive.")
    metres = _length(pixels, "Pixel count") * pitch
    return _length(metres)


def meters_to_um(meters: float) -> float:
    """Convert metres to micrometres for display."""
    return _length(meters) * 1e6


def meters_to_nm(meters: float) -> float:
    """Convert metres to nanometres for display."""
    return _length(meters) * 1e9
