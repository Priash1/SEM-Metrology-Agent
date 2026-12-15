"""Generate a deterministic specimen and a noisy SEM-like grayscale observation.

Only the renderer and offline evaluation need access to the specimen geometry.
The measurement pipeline receives a Frame without any ground-truth annotations.
"""

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from config.settings import (
    DEFAULT_BLUR_PX,
    DEFAULT_NOISE,
    DEFAULT_SEED,
    MOCK_PIXEL_SIZE_M,
)
from src.microscope.image_acquisition import Frame


@dataclass(frozen=True)
class Specimen:
    """Ideal drawing primitives in pixels for a synthetic 640 x 448 field."""

    electrodes: tuple[tuple[int, int, int, int], ...]  # left, top, width, height
    pillars: tuple[tuple[int, int, int], ...]  # centre x, centre y, radius


def make_specimen(seed: int) -> Specimen:
    """Vary the feature dimensions and spacing within non-overlapping regions."""
    rng = np.random.default_rng(seed)

    def jitter() -> int:
        return int(rng.integers(-12, 13))

    return Specimen(
        electrodes=(
            (72 + jitter(), 56 + jitter(), int(rng.integers(36, 65)), 230 + jitter()),
            (204 + jitter(), 74 + jitter(), int(rng.integers(20, 29)), 194 + jitter()),
        ),
        pillars=(
            (390 + jitter(), 122 + jitter(), int(rng.integers(46, 57))),
            (538 + jitter(), 252 + jitter(), int(rng.integers(34, 41))),
            (365 + jitter(), 332 + jitter(), int(rng.integers(21, 28))),
        ),
    )


@dataclass(frozen=True)
class MockSEM:
    """Reproducible single-frame source with adjustable Gaussian blur and noise."""

    seed: int = DEFAULT_SEED
    blur_px: float = DEFAULT_BLUR_PX
    noise: float = DEFAULT_NOISE
    pixel_size_m: float = MOCK_PIXEL_SIZE_M

    def acquire(self) -> Frame:
        """Render the detector signal, blur the optics, then add read noise."""
        if self.seed < 0:
            raise ValueError("Seed must be non-negative.")
        if any(not isfinite(x) or x < 0 for x in (self.blur_px, self.noise)):
            raise ValueError("Blur and noise must be finite and non-negative.")

        specimen = make_specimen(self.seed)
        # Separate random streams keep the geometry fixed while imaging settings vary.
        rng = np.random.default_rng([self.seed, 1])
        signal = np.zeros((448, 640), dtype=np.float32)
        for x, y, width, height in specimen.electrodes:
            signal[y : y + height, x : x + width] = 148
        for x, y, radius in specimen.pillars:
            cv2.circle(signal, (x, y), radius, 163, thickness=-1)
        for y in (335, 361, 387):
            signal[y : y + 6, 53:257] = 135

        # A bright rim and a gently varying background approximate SEM contrast.
        rim = signal - cv2.erode(signal, np.ones((3, 3), np.uint8))
        signal += 0.18 * rim
        signal += np.linspace(35, 44, signal.shape[1], dtype=np.float32)
        if self.blur_px:
            signal = gaussian_filter(signal, sigma=self.blur_px)
        signal += rng.normal(0.0, self.noise, size=signal.shape)
        image = np.clip(np.rint(signal), 0, 255).astype(np.uint8)
        return Frame(image=image, readouts={"pixel": self.pixel_size_m})
