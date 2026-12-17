"""Analyze a mock or saved frame, inspect the track or acquire a sandbox frame."""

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
        "--mode",
        choices=("mock", "saved", "sandbox", "list-challenges",
                 "demo", "measure", "sandbox-run", "discover"),
        default="mock",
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
    saved = parser.add_argument_group("offline saved-image analysis")
    saved.add_argument("--image", type=Path, help="Native grayscale PNG")
    saved.add_argument("--readouts", type=Path, help="Matching JSON (default: beside PNG)")
    saved.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                       help="Manual image-space crop, default automatic")
    saved.add_argument("--polarity", choices=("bright", "dark"), help="Band contrast (default bright)")
    saved.add_argument("--sensitivity", action="store_true", help="Run offline perturbation checks")
    auto = parser.add_argument_group("universal workflow (demo, measure, sandbox-run, discover)")
    auto.add_argument("--quantity", choices=("width", "gap", "adjacent_spacing", "unit_period"),
                      help="Requested quantity (default width)")
    auto.add_argument("--selector", choices=("auto", "all", "min", "max"),
                      help="Which population when several exist (default auto: reject if ambiguous)")
    auto.add_argument("--challenge-json", type=Path,
                      help="Saved official challenge entry to build the task spec from")
    auto.add_argument("--task-id", help="Challenge id to select from a multi-challenge JSON listing")
    auto.add_argument("--accounting", choices=("conservative", "documented", "per_call"),
                      help="Local action accounting (default conservative: keys + waits)")
    auto.add_argument("--sim-seed", type=int, help="Offline synthetic specimen seed (demo)")
    auto.add_argument("--specimen", help="Sandbox specimen key (sandbox-run; default from the task spec, else mems)")
    auto.add_argument("--sandbox-seed", type=int, help="Sandbox specimen seed (sandbox-run)")
    auto.add_argument("--advisor", choices=("none", "stub", "claude"),
                      help="High-level advisor (default stub; claude needs credentials)")
    args = parser.parse_args(argv)
    workflow_modes = ("demo", "measure", "sandbox-run", "discover")
    if args.mode not in workflow_modes and any(
        x is not None for x in (args.quantity, args.selector, args.challenge_json, args.sim_seed,
                                args.specimen, args.sandbox_seed, args.advisor)
    ):
        parser.error("Workflow options apply only to demo, measure, sandbox-run and discover")
    if args.mode == "measure" and args.image is None:
        parser.error("--mode measure requires --image")
    if args.mode != "mock" and any(
        x is not None for x in (args.task, args.seed, args.blur, args.noise)
    ):
        parser.error("--task, --seed, --blur and --noise apply only to mock mode")
    if args.challenge_id is not None and args.mode != "list-challenges":
        parser.error("--challenge-id requires --mode list-challenges")
    if args.mode == "saved" and args.image is None:
        parser.error("--mode saved requires --image")
    if args.mode not in ("saved", "measure") and any(
        (args.image, args.readouts, args.roi, args.polarity, args.sensitivity)
    ):
        parser.error("Saved-image options require --mode saved or measure")
    if args.mode == "measure" and args.sensitivity:
        parser.error("--sensitivity applies to --mode saved")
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

    if args.mode == "saved":
        from src.agent.saved import run_saved

        return run_saved(
            args.image, args.readouts, root=root,
            roi=tuple(args.roi) if args.roi is not None else None,
            polarity=args.polarity or "bright", sensitivity=args.sensitivity,
        )

    if args.mode in ("demo", "measure", "sandbox-run", "discover"):
        return _run_workflow_mode(args, root)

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


def _spec(args: argparse.Namespace):
    from dataclasses import replace

    from src.agent.spec import default_mems_spec, spec_for_task

    if args.challenge_json is not None:
        spec = spec_for_task(str(args.challenge_json), args.task_id)
    else:
        if args.task_id:
            raise ValueError("--task-id needs --challenge-json.")
        spec = default_mems_spec(args.quantity or "width", args.selector or "auto")
    overrides: dict[str, Any] = {}
    if args.quantity and args.challenge_json is not None:
        overrides["quantity"] = args.quantity
    if args.selector and args.challenge_json is not None:
        overrides["selector"] = args.selector
    if args.polarity:
        overrides["polarity"] = args.polarity
    if args.accounting:
        overrides["budget"] = replace(spec.budget, accounting=args.accounting)
    return replace(spec, **overrides) if overrides else spec


def _run_workflow_mode(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    from src.agent.llm import make_advisor

    advisor = make_advisor(args.advisor or "stub")
    if args.mode == "discover":
        from src.agent.offline import discover

        return discover(root, advisor=advisor if args.advisor == "claude" else None)
    spec = _spec(args)
    if not spec.executable:
        raise ValueError(f"No executable measurement family for {spec.target_structure}/{spec.quantity}.")
    if args.mode == "measure":
        from src.agent.offline import measure_saved

        return measure_saved(args.image, spec, args.readouts,
                             tuple(args.roi) if args.roi is not None else None, root=root)
    if args.mode == "demo":
        from src.agent.autonomous import run_offline_demo

        return run_offline_demo(seed=args.sim_seed if args.sim_seed is not None else 8,
                                spec=spec, root=root, llm=advisor)
    from src.agent.autonomous import run_sandbox

    return run_sandbox(spec=spec, root=root, llm=advisor,
                       specimen=args.specimen or spec.specimen or "mems",
                       seed=args.sandbox_seed)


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
        return 0 if result["status"] in ("success", "completed", "accepted") else 1
    except (SEMClientError, ValueError, OSError, cv2.error, RuntimeError) as exc:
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
