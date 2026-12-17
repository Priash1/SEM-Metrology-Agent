# Universal SEM Metrology Agent

Microscopy Hackathon 3, Challenge 3.3. An autonomous, **sandbox-only** agent that drives the
SEM digital twin through the official `semtwin` client and measures MEMS electrode geometry.
It runs survey → target selection → centring → magnification → manual focus → astigmatism → fresh
frames → multi-method subpixel measurement → validation, and returns a structured SI result with
visual evidence.

Numerical work is deterministic. Pixel calibration, edge fitting, focus loops, budgets and
safety checks never depend on an LLM. Claude is an optional advisor for task interpretation,
choosing between ambiguous targets and evidence review. It cannot change a number, override a
rejection, or send instrument commands.

> **Safety.** The application cannot start, restart, submit or give up a scored challenge, or
> register an operator. It also cannot modify sessions it did not create. These rules are
> enforced at the HTTP transport (`src/microscope/guard.py`, an explicit allowlist that denies
> unknown operations), and tests prove that refused requests are never transmitted.

## Install

Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt        # offline pipeline
.\.venv\Scripts\python.exe -m pip install -r requirements-live.txt   # + semtwin, anthropic (optional)
```

Live access reads `SEMTWIN_URL` and `SEMTWIN_KEY` from the environment only. The code never
reads `.env`. The Claude advisor uses `ANTHROPIC_API_KEY` or an `ant auth login` profile.

## Commands

| Purpose | Command | Network |
| --- | --- | --- |
| Tests | `python -m pytest -q` | none |
| **Offline autonomous demo** (synthetic twin) | `python main.py --mode demo --sim-seed 8 --quantity width` | none |
| Offline demo of an official task spec | `python main.py --mode demo --challenge-json official_challenges.json --task-id um-mems-gap --sim-seed 3` | none |
| Measure a saved frame | `python main.py --mode measure --image data/raw/<frame>.png --quantity width` | none |
| **Benchmark** | `python -m src.benchmark --seeds 1 2 4 6 7 9 10 12` | none |
| **Autonomous sandbox run** (official MEMS spec, sandbox session) | `python main.py --mode sandbox-run --challenge-json official_challenges.json --task-id um-mems-width` | sandbox only |
| Same-geometry live comparison (controlled sandbox seed) | add `--sandbox-seed N` to the sandbox run, same N for width, gap and pitch | sandbox only |
| Reprocess saved live runs offline (selection replay + current measurement code) | `python -m src.agent.reprocess outputs/runs/<sandbox_run_dir> ...` | none |
| Read-only task discovery | `python main.py --mode discover` | GET only |
| Legacy Phase-1 modes | `--mode mock`, `--mode saved`, `--mode sandbox`, `--mode list-challenges` | as before |

Common options: `--quantity {width,gap,adjacent_spacing,unit_period}`,
`--selector {auto,all,min,max}` (which population when there are several; `auto` rejects an
ambiguous request instead of guessing), `--challenge-json <file>` (a saved challenge entry or the full
read-only listing; then `--task-id <id>` picks the task and its specimen, tolerance and budget),
`--accounting {conservative,documented,per_call}` (local action counting; default `conservative`
= every written key and every wait; `documented` = every written key, waits cost time only, as in
the official semtwin docs; a server-reported counter always wins if larger),
`--advisor {none,stub,claude}` (default `stub`, deterministic).

Each run writes `outputs/runs/<run_id>/`:

| Artifact | Contents |
| --- | --- |
| `result.json` | Structured result: spec, SI value or rejection reasons, uncertainty components, checks, phases, budget, advisor notes |
| `frames/*.png` + `.json` | Native 16-bit frames with their instrument readouts (survey, focused survey, final frames) |
| `03_survey_candidates.png` | Detected candidate structures and the selection |
| `focus_history.png/.csv` | Every focus and stigmator evaluation |
| `11_measurement_overlay.png` | Selected ROI and detected edges on the final frame |
| `12_profiles.png` | Rectified intensity profiles with the edges from each method |
| `analysis.json` | Per-band widths, gaps and centres for every method; unit cell; quality metrics |
| `actions.jsonl` | Every instrument operation in order (no secrets) |

## How it works

| Layer | Module | Role |
| --- | --- | --- |
| Safety | `src/microscope/guard.py` | HTTP allowlist, session ownership, sandbox quota |
| Budget | `src/microscope/budget.py` | Wall, simulated and server time; conservative/documented action, HTTP and LLM accounting; safety reserve |
| Optics | `src/control/optics.py` | Band-pass sharpness; bounded early-stopping focus and stigmation searches that check the reserve before every frame |
| Session | `src/microscope/session.py` | Schema-validated, budgeted writes; reconciles after an ambiguous failure instead of resending |
| Offline twin | `src/microscope/sim_instrument.py` | Independent synthetic SEM with ground truth (not derived from the competition simulator) |
| Detection | `src/detection/periodic_roi.py` | Fourier and phase-support periodic ROI finder |
| Measurement | `src/measurement/electrodes.py` | Band segmentation; threshold, max-gradient and erf edges plus a 2-D contour cross-check; unit-cell and population detection |
| Decision | `src/measurement/decision.py` | Requested definition, sufficiency checks, internal uncertainty, accept or reject |
| Task spec | `src/agent/spec.py` | Validated universal spec (structure, quantity, selector, tolerance, budget, locks) |
| Workflow | `src/agent/workflow.py` | One recipe for every task; bounded reacquisition |
| Advisor | `src/agent/llm.py` | Claude Opus 5.5 structured outputs, refusal fallback, persistent cost ledger, $100 cap |

Measurement definitions: **width** is the edge-to-edge extent of one electrode. **gap** is the
clearance between adjacent electrodes. **adjacent_spacing** is the centre distance between
neighbours. **unit_period** is the centre distance between equivalent electrodes one repeat
apart. Alternating gaps and two electrode populations are detected, not assumed away.

## Status

See [PROGRESS.md](PROGRESS.md), [TASK_COVERAGE.md](TASK_COVERAGE.md),
[VALIDATION_REPORT.md](VALIDATION_REPORT.md), [DEMO_SCRIPT.md](DEMO_SCRIPT.md) and
[SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md). In short: the software and offline
validation are in place. The autonomous sandbox run has **not** yet been demonstrated because no
live credentials were available in this development session. Accuracy against an independent
reference has **not** been established.
