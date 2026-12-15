"""Run a local SEM measurement, inspect the challenge track or save a sandbox frame."""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import cv2

from config.settings import DEFAULT_BLUR_PX, DEFAULT_NOISE, DEFAULT_SEED, ROOT
from src.agent.task_parser import parse_task
from src.microscope.mock_sem import MockSEM
from src.microscope.sem_client import SEMClient, SEMClientError
from src.preprocessing import focus_score
from src.utils.logger import configure_logging
from src.utils.storage import run_id, save_frame


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Keep local task names and live challenge identifiers separate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("mock", "sandbox", "list-challenges"), default="mock"
    )
    parser.add_argument(
        "--task", type=parse_task, help="Local width, diameter or distance task"
    )
    parser.add_argument("--seed", type=int, help="Synthetic specimen and noise seed")
    parser.add_argument("--blur", type=float, help="Mock Gaussian blur sigma in pixels")
    parser.add_argument(
        "--noise", type=float, help="Mock noise sigma in grayscale levels"
    )
    parser.add_argument(
        "--challenge-id", help="Read one description in list-challenges mode"
    )
    args = parser.parse_args(argv)
    if args.mode != "mock" and any(
        x is not None for x in (args.task, args.seed, args.blur, args.noise)
    ):
        parser.error("--task, --seed, --blur and --noise apply only to mock mode")
    if args.challenge_id is not None and args.mode != "list-challenges":
        parser.error("--challenge-id requires --mode list-challenges")
    return args


def run(args: argparse.Namespace, root: Path = ROOT) -> dict[str, Any]:
    """Dispatch one explicitly requested operation. The default has no network access."""
    if args.mode == "mock":
        from src.agent.controller import run_mock

        source = MockSEM(
            seed=args.seed if args.seed is not None else DEFAULT_SEED,
            blur_px=args.blur if args.blur is not None else DEFAULT_BLUR_PX,
            noise=args.noise if args.noise is not None else DEFAULT_NOISE,
        )
        return run_mock(args.task or "width", source, root=root)

    with SEMClient() as client:
        if args.mode == "list-challenges":
            result: dict[str, Any] = {"mode": args.mode, "status": "success"}
            if args.challenge_id is None:
                result["challenges"] = client.list_challenges()
            else:
                result["challenge"] = client.describe_challenge(args.challenge_id)
            return result
        frame = client.acquire_sandbox()

    # Persist the native 16-bit frame after the owned session has been released.
    path = Path("data") / "raw" / f"{run_id('sandbox')}.png"
    save_frame(root / path, frame)
    return {
        "mode": "sandbox",
        "status": "success",
        "image": path.as_posix(),
        "readouts": path.with_suffix(".json").as_posix(),
        "pixel_size_m": frame.pixel_size_m,
        "focus_laplacian_variance": focus_score(frame.image),
    }


def main(argv: list[str] | None = None) -> int:
    """Print JSON on stdout and use a nonzero exit code for failed operations."""
    args = parse_args(argv)
    logger = logging.getLogger("sem_agent")
    try:
        configure_logging(ROOT)
        result = run(args)
        logger.info(
            "mode=%s status=%s run=%s",
            args.mode,
            result["status"],
            result.get("run_id", "-"),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] == "success" else 1
    except (SEMClientError, ValueError, OSError, cv2.error) as exc:
        # Remote exceptions are sanitized in SEMClient. Never log the exception payload.
        logger.error("mode=%s failure=%s", args.mode, type(exc).__name__)
        message = (
            str(exc)
            if isinstance(exc, (SEMClientError, ValueError))
            else (
                "Could not read, process or save an image. Check the output path and disk space."
            )
        )
        print(
            json.dumps({"mode": args.mode, "status": "failure", "error": message}),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
