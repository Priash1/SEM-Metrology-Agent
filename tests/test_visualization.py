"""Verify legible overlays on native-depth input and an explicit failure panel."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pytest

from src.detection import detect
from src.measurement import measure_diameter
from src.utils.visualization import save_visualization


@pytest.mark.parametrize("with_target", [True, False])
def test_render_preserves_raw_frame(with_target: bool) -> None:
    """The success image alone should contain the yellow measurement marking."""
    view = np.zeros((120, 160), np.uint8)
    if with_target:
        cv2.circle(view, (80, 60), 21, 255, -1)
    raw = view.astype(np.uint16) * 257
    before = raw.copy()
    detection = detect(view)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "figures" / "test.png"
        save_visualization(
            path,
            original=raw,
            processed=view,
            detection=detection,
            measurement=measure_diameter(detection.objects) if with_target else None,
            pixel_size_m=5e-9,
            task="measure_pillar_diameter",
            focus=0.0,
            error=None if with_target else "No pillar detected.",
        )
        output = cv2.imread(str(path))
    np.testing.assert_array_equal(raw, before)
    # OpenCV reads color channels in blue, green, red order.
    assert output is not None
    height, width = output.shape[:2]
    b, g, r = cv2.split(output[height // 2 :, width // 2 :])
    assert bool(np.any((r > 240) & (g > 200) & (b < 140))) == with_target
