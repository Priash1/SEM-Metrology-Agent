"""End-to-end tests, including failures, saved artifacts and synthetic truth."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from main import parse_args, run
from src.agent.controller import run_mock
from src.agent.task_parser import Task, parse_task
from src.evaluation import evaluate
from src.microscope.image_acquisition import Frame
from src.microscope.mock_sem import MockSEM
from src.preprocessing import focus_score


@pytest.mark.parametrize("task", list(Task))
def test_task_commands(task: Task) -> None:
    """The short and descriptive command names select the same offline rule."""
    assert parse_task(task.name.lower()) == parse_task(task.value) == task


def test_separate_mock_and_live_commands() -> None:
    """The CLI defaults to offline operation and rejects mixed-mode arguments."""
    assert parse_args([]).mode == "mock"
    with pytest.raises(SystemExit):
        parse_args(["--mode", "sandbox", "--task", "width"])
    with pytest.raises(SystemExit):
        parse_args(["--challenge-id", "demo"])
    with pytest.raises(ValueError):
        parse_task("unknown")


def test_synthetic_accuracy_and_error_formulas() -> None:
    """Exercise all three algorithms on different geometries with default noise."""
    results = evaluate([0, 7, 17, 42, 49])
    assert len(results) == 15
    assert (results["status"] == "success").all()
    assert results.groupby("task")["reference_pixels"].nunique().min() > 1
    absolute = (results["measurement_pixels"] - results["reference_pixels"]).abs()
    np.testing.assert_allclose(results["absolute_error_pixels"], absolute)
    np.testing.assert_allclose(results["absolute_error_m"], absolute * 5e-9)
    np.testing.assert_allclose(
        results["relative_error_pct"], 100 * absolute / results["reference_pixels"]
    )
    # Local regression tolerances for these generated frames only.
    tolerances = {Task.WIDTH: 1.0, Task.DIAMETER: 1.5, Task.DISTANCE: 0.5}
    assert (absolute <= results["task"].map(tolerances)).all()


def test_simulator_adjustments_do_not_change_ground_truth() -> None:
    """Changing the simulated optics leaves the original pixel grid intact."""
    sharp = MockSEM(blur_px=0, noise=0).acquire()
    blurred = MockSEM(blur_px=3.0, noise=0).acquire()
    noisy = MockSEM(blur_px=0, noise=8).acquire()
    assert sharp.readouts == blurred.readouts == noisy.readouts == {"pixel": 5e-9}
    assert focus_score(sharp.image) > focus_score(blurred.image)
    assert not np.array_equal(sharp.image, noisy.image)
    np.testing.assert_array_equal(
        noisy.image, MockSEM(blur_px=0, noise=8).acquire().image
    )
    with pytest.raises(ValueError):
        MockSEM(blur_px=-1).acquire()


@pytest.mark.parametrize(
    "readouts", [{}, {"pixel": 0}, {"pixel": float("nan")}, {"pixel": True}]
)
def test_no_fallback_calibration(readouts: dict) -> None:
    """Missing or unusable readouts must never use the synthetic scale."""
    with pytest.raises(ValueError, match="pixel"):
        Frame(np.ones((128, 128), np.uint16), readouts)


def test_save_artifacts_and_preserve_frame() -> None:
    """Run the default CLI path and read its files back from disk."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        result = run(parse_args([]), root)
        assert result["status"] == "success"
        assert result["task"] == Task.WIDTH
        assert (
            result["measurement_m"]
            == result["measurement_pixels"] * result["pixel_size_m"]
        )
        name = result["run_id"]
        report = root / "outputs" / "measurements" / name
        assert json.loads(report.with_suffix(".json").read_text()) == result
        with report.with_suffix(".csv").open(newline="", encoding="utf-8") as file:
            (row,) = csv.DictReader(file)
        assert float(row["measurement_nm"]) == result["measurement_nm"]
        assert (root / result["visualization"]).is_file()
        assert (root / "data" / "processed" / f"{name}.png").is_file()
        original = root / "data" / "synthetic" / f"{name}.png"
        saved = cv2.imread(str(original), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(saved, MockSEM().acquire().image)
        assert (
            json.loads(original.with_suffix(".json").read_text())["pixel"]
            == result["pixel_size_m"]
        )


def test_failed_detection_persists_no_invented_length() -> None:
    """A blank frame gets an explicit failure, missing dimensions and a diagnostic."""
    source = Mock()
    source.acquire.return_value = Frame(
        np.zeros((96, 128), np.uint8), {"pixel": 1.2e-8}
    )
    with TemporaryDirectory() as directory:
        root = Path(directory)
        result = run_mock("diameter", source, root=root)
        assert result["status"] == "failure" and result["error"]
        assert result["pixel_size_m"] == 1.2e-8
        assert all(
            result[field] is None
            for field in ("measurement_pixels", "measurement_m", "measurement_nm")
        )
        assert (root / result["visualization"]).is_file()
        saved = next((root / "outputs" / "measurements").glob("*.json"))
        assert json.loads(saved.read_text()) == result


def test_sandbox_cli_preserves_native_pixels_and_readouts() -> None:
    """Mock the adapter, verify snapshot isolation and lossless 16-bit persistence."""
    image = np.arange(256 * 256, dtype=np.uint16).reshape(256, 256)
    readouts = {"pixel": 8.3e-9, "stage": {"x": 1.2e-6}}
    frame = Frame(image, readouts)
    readouts["stage"]["x"] = 0.0
    assert not frame.image.flags.writeable
    assert frame.readouts["stage"]["x"] == 1.2e-6
    with TemporaryDirectory() as directory, patch("main.SEMClient") as adapter:
        root = Path(directory)
        adapter.return_value.__enter__.return_value.acquire_sandbox.return_value = frame
        result = run(parse_args(["--mode", "sandbox"]), root)
        saved = cv2.imread(str(root / result["image"]), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(saved, frame.image)
        assert saved.dtype == np.uint16
        assert result["pixel_size_m"] == 8.3e-9
        assert json.loads((root / result["readouts"]).read_text()) == frame.readouts
