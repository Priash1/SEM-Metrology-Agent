"""Project-relative paths and defaults for the offline simulator only."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOCK_PIXEL_SIZE_M = 5e-9
DEFAULT_SEED = 42
DEFAULT_BLUR_PX = 1.2
DEFAULT_NOISE = 6.0
