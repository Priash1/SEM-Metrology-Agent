"""SI calibration examples and rejection of unusable scales."""

import pytest

from src.measurement.calibration import meters_to_nm, meters_to_um, pixels_to_meters


def test_five_nanometres_per_pixel() -> None:
    """The 48-pixel reference interval should span 240 nanometres."""
    metres = pixels_to_meters(48, 5e-9)
    assert metres == pytest.approx(2.4e-7, abs=1e-18)
    assert meters_to_nm(metres) == pytest.approx(240)
    assert meters_to_um(metres) == pytest.approx(0.24)


def test_subpixel_length_is_not_rounded() -> None:
    """Conversion must preserve fractional pixel estimates."""
    assert pixels_to_meters(1.25, 2e-6) == pytest.approx(2.5e-6)
    assert pixels_to_meters(0, 3e-9) == 0


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf"), True, None])
def test_reject_invalid_calibration(scale: float) -> None:
    """An unusable calibration must never turn into a physical measurement."""
    with pytest.raises(ValueError):
        pixels_to_meters(4, scale)


@pytest.mark.parametrize("pixels", [-1.0, float("inf"), float("nan")])
def test_reject_invalid_distance(pixels: float) -> None:
    """Distances must be finite and non-negative."""
    with pytest.raises(ValueError):
        pixels_to_meters(pixels, 5e-9)
