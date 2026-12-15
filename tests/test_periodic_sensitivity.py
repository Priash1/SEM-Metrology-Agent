"""Verify perturbation geometry and accounting independently of edge detection."""

import json

import numpy as np
import pytest

import src.periodic_sensitivity as sensitivity


def _result(scale: float = 1.0) -> dict:
    """Deliberately offset each method so a shared baseline would fail."""
    methods = {
        method: {"width": w * scale, "gap": (24 - w) * scale, "pitch": 24 * scale}
        for method, w in (("intensity", 10), ("gradient", 11), ("contour", 12))
    }
    return {
        "methods": methods,
        "measurements": dict(methods["gradient"]),
        "reasons": {"width": None, "gap": None, "pitch": None},
    }


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_experiments_use_native_pixels_and_independent_references(monkeypatch, dtype):
    """Exercise all 13 cases on a patterned target with full-range intensities."""
    image = np.zeros((128, 160), dtype=dtype)
    maximum = np.iinfo(dtype).max
    image[16:112, 16:144] = np.tile([0, maximum // 2, maximum, maximum // 2], (96, 32))
    original = image.copy()
    roi = (16, 16, 128, 96)
    calls = []

    def analyze(frame, region):
        assert frame.dtype == dtype
        x, y, w, h = region
        assert 0 < w <= frame.shape[1] - x and 0 < h <= frame.shape[0] - y
        calls.append((frame.copy(), region))
        return _result(frame.shape[0] / image.shape[0])

    monkeypatch.setattr(sensitivity, "_analyze", analyze)
    rows = sensitivity.evaluate_sensitivity(image, 5e-9, roi)
    assert len(calls) == 13
    assert len(rows) == 13 * 4 * 3
    assert len({(r["case"], r["method"], r["metric"]) for r in rows}) == len(rows)
    json.dumps(rows, allow_nan=False)
    assert all(r["delta_pct"] == pytest.approx(0, abs=1e-10) for r in rows)
    assert {r["status"] for r in rows} == {"diagnostic", "accepted"}

    # Each entry represents one separate call to the estimator, including both
    # rotations. The transformed images cannot use a cached baseline profile.
    cases = {(row["perturbation"], row["setting"]): call for row, call in zip(rows[::12], calls)}
    for level in (0.08, 0.20):
        assert not np.array_equal(cases["noise", level][0], image)
    for sigma in (0.8, 2.0):
        assert not np.array_equal(cases["blur", sigma][0], image)
    assert not np.array_equal(cases["rotation", -8.0][0], cases["rotation", 8.0][0])
    for angle in (-8.0, 8.0):
        x, y, w, h = cases["rotation", angle][1]
        assert x + w / 2 == 80 and y + h / 2 == 64
        assert w < roi[2] and h < roi[3]
    for retained in (0.75, 0.90):
        x, y, w, h = cases["roi", retained][1]
        assert x > roi[0] and y > roi[1] and x + w < 144 and y + h < 112
    high_gain = cases["contrast", 1.35][0]
    assert high_gain[20, 16] == 0 and high_gain[20, 18] == maximum
    assert np.array_equal(original, image)
    repeat = sensitivity.evaluate_sensitivity(image, 5e-9, roi)
    assert rows == repeat
    np.testing.assert_array_equal(calls[1][0], calls[14][0])


def test_resolution_preserves_pitch_and_target_on_odd_sized_frame(monkeypatch):
    """The ROI rounds inward even when frame or crop edges fall between pixels."""
    image = np.zeros((103, 151), dtype=np.uint16)
    roi = (13, 17, 119, 81)
    image[17:98, 13:132] = 27000

    def analyze(frame, region):
        if frame.shape == image.shape:
            return _result()
        scale = {(78, 114): 0.75, (52, 76): 0.5}[frame.shape]
        x, y, w, h = region
        assert x >= 13 * scale and y >= 17 * scale
        assert x + w <= 132 * scale and y + h <= 98 * scale
        assert np.all(frame[y : y + h, x : x + w] == 27000)
        return _result(scale)

    monkeypatch.setattr(sensitivity, "_analyze", analyze)
    rows = sensitivity.evaluate_sensitivity(image, 2.5e-9, roi)
    scaled = [row for row in rows if row["perturbation"] == "resolution"]
    assert len(scaled) == 24
    for row in scaled:
        assert row["pixel_size_m"] == 2.5e-9 / row["setting"]
        assert row["value_m"] == pytest.approx(row["baseline_m"], rel=1e-12, abs=0)


def test_missing_estimates_rejections_and_signed_changes(monkeypatch):
    """Keep failures in the output, including missing baseline references."""
    image = np.full((96, 96), 127, dtype=np.uint8)
    roi = (12, 12, 72, 72)

    def analyze(frame, region):
        if frame.shape != image.shape:
            raise ValueError("No periodic profile.")
        changed_roi = region != roi
        result = _result(0.9 if changed_roi else 1.0)
        if not changed_roi:
            result["methods"]["contour"]["gap"] = None
        result["measurements"]["width"] = None
        result["reasons"]["width"] = "Method disagreement."
        result["methods"]["gradient"]["gap"] = float("nan")
        return result

    monkeypatch.setattr(sensitivity, "_analyze", analyze)
    rows = sensitivity.evaluate_sensitivity(image, 4e-9, roi)
    json.dumps(rows, allow_nan=False)
    failures = [r for r in rows if r["perturbation"] == "resolution"]
    assert len(failures) == 24
    assert all(r["status"] == "rejected" and r["reason"] == "No periodic profile." for r in failures)
    assert all(r["value_m"] is None and r["delta_pct"] is None for r in failures)

    crop = {(r["method"], r["metric"]): r for r in rows if r["case"] == "roi_0.75"}
    assert crop["consensus", "width"]["status"] == "rejected"
    assert crop["consensus", "width"]["reason"] == "Method disagreement."
    assert crop["consensus", "width"]["value_px"] is None
    assert crop["gradient", "gap"]["status"] == "unavailable"
    assert crop["contour", "gap"]["value_px"] is not None
    assert crop["contour", "gap"]["baseline_m"] is None
    assert crop["contour", "gap"]["delta_m"] is None
    assert crop["intensity", "width"]["delta_pct"] == pytest.approx(-10.0)
    assert crop["intensity", "width"]["delta_m"] == pytest.approx(-4e-9)


@pytest.mark.parametrize("roi", [(-1, 0, 10, 10), (0, 0, 32, 90), (1, 0, 0, 5), (1.2, 0, 5, 5)])
def test_invalid_roi_is_not_clipped_to_unrelated_pixels(roi):
    with pytest.raises(ValueError, match="ROI"):
        sensitivity.evaluate_sensitivity(np.zeros((32, 32), dtype=np.uint8), 3e-9, roi)
