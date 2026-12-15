"""Shared frame contract for mock and sandbox acquisition."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Frame:
    """Own a read-only grayscale image and a snapshot of its instrument readouts."""

    image: NDArray[np.uint8] | NDArray[np.uint16]
    readouts: Mapping[str, Any]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.image, np.ndarray)
            or self.image.ndim != 2
            or self.image.size == 0
            or self.image.dtype not in (np.uint8, np.uint16)
        ):
            raise ValueError("Expected a non-empty 2-D uint8 or uint16 SEM image.")
        if not isinstance(self.readouts, Mapping) or "pixel" not in self.readouts:
            raise ValueError("Expected frame readouts containing 'pixel' in metres.")
        pixel = self.readouts["pixel"]
        if (
            isinstance(pixel, bool)
            or not isinstance(pixel, Real)
            or not isfinite(pixel)
            or pixel <= 0
        ):
            raise ValueError(
                "Frame readouts require a positive, finite 'pixel' in metres."
            )
        # Keep a snapshot even if a source reuses its acquisition buffer.
        original = self.image.copy()
        original.setflags(write=False)
        object.__setattr__(self, "image", original)
        object.__setattr__(
            self, "readouts", MappingProxyType(deepcopy(dict(self.readouts)))
        )

    @property
    def pixel_size_m(self) -> float:
        """Return the pitch of this frame, without a fallback calibration."""
        return float(self.readouts["pixel"])


class ImageSource(Protocol):
    """Minimum interface for a calibrated frame source."""

    def acquire(self) -> Frame:
        """Acquire one frame, including its matching metadata."""
        ...
