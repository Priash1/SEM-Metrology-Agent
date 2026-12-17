# Submission and execution-readiness checklist

Official (scored) execution is **disabled** in this codebase. The guard has no allowlisted route
for start, submit, give-up or restart. Enabling scored runs would need a separate, explicit team
decision and a code change with its own review. The checklist below prepares for that decision
but does not make it.

## A. Hackathon deliverables

| Item | Status |
| --- | --- |
| Code on branch `feature/priash-ai` | Code: commit 7b666b4. Final documentation (README, summary, demo script, checklist, validation report): the following commit |
| README with reproducible commands | Done. The Status section has the live results and limitations |
| ~2-minute video | **Not recorded.** The script, timestamps and asset list are in DEMO_SCRIPT.md (saved live runs only) |
| 1–2 page summary | Done: FINAL_PROJECT_SUMMARY.md |
| Offline tests | 147 passed (final run, 2026-12-17) |
| Evidence images | Local only (`outputs/` is git-ignored). Keep the three run folders for the video |
| Submission form | Not done (deadline per previous notes: 17 Dec 2026, 23:59 EST) |

## B. Before any live sandbox run

- [ ] `SEMTWIN_URL` and `SEMTWIN_KEY` set in the shell environment (never in code, never from `.env`)
- [ ] `python -m pytest -q` passes, including `tests/test_safety.py`
- [ ] No viewer tab open on the competition server
- [ ] Run `python main.py --mode sandbox-run --challenge-json official_challenges.json --task-id um-mems-width` (then `um-mems-gap`, `um-mems-pitch`)
- [ ] Inspect `result.json` → `phases` (actions per phase, `evaluations`, `stopped`), `budget`, `measurement.reasons`, `alternative_definition_offsets_rel`; inspect `03_survey_candidates.png` (comb selected?) and the overlay
- [ ] Run width, gap and pitch with the same `--sandbox-seed N` (same geometry), then repeat on 2–3 more seeds
- [ ] After each run: `python -m src.agent.reprocess outputs/runs/<run>`; check `phases` → `select` (a comb, not the spring), `plan`, `measure`, and `measurement.uncertainty.definition_limited`
- [ ] Pitch first (seed 101; the saved frames reprocess to accepted): `python main.py --mode sandbox-run --challenge-json official_challenges.json --task-id um-mems-pitch --sandbox-seed 101`. In `result.json`, check:
  - `measurement.comb` (`band_labels` alternating, `labels_consistent`);
  - `measurement.pitch_cross_check` (autocorrelation, Fourier, moving vs fixed);
  - the `plan` phases (zoom to about 600×);
  - `reprocess/` overlays (red lines only inside the finger overlap).
- [ ] Width, then gap (seed 101): `python main.py --mode sandbox-run --challenge-json official_challenges.json --task-id um-mems-width --sandbox-seed 101` (same command with `um-mems-gap`). In `result.json`, check:
  - `phases` → `inspect.srot_schema` (unit range);
  - `plan` (factor ≈ 2.3, final magnification ≈ 1400–1700×);
  - `scan_dither` (`kept`, `turned_deg` ≈ 2);
  - `measurement.grid_lock.effective_lock` (low once dithered);
  - `measurement.rejected_definitions`;
  - `measurement.uncertainty.components_rel`.
- [x] Live seed-101 results recorded (VALIDATION_REPORT §000000):
  - pitch accepted, 16.9657 µm;
  - width accepted, 3.9763 µm;
  - gap rejected, U 4.77 %, definition-limited.
- [x] The gap beam-energy test ran (5 kV, blur −23 %, reverted by the saturation rule). The limitation is documented; no further gap runs are planned.
- [ ] Known limitations to state in any write-up:
  - 4.3 % clipped rims in the 1449× frames, and saturation is not a validation gate;
  - the scale is not validated against a reference;
  - the pitch drifts 0.25 % across magnifications.
- [ ] Record outcomes in VALIDATION_REPORT.md section 4

## C. Before any scored run (team decision, not part of this work)

- [ ] Read-only discovery done (`--mode discover`); every task's `answer_format`, `budget`, `timing`, `clock`, `locked` reviewed
- [ ] The requested definition (which width, which gap, which pitch) confirmed from the official text for each task
- [ ] Action accounting confirmed against server `run.actions_used`. The default is conservative (per key and per wait); `documented` (per key, waits cost time only) is available but unconfirmed against a server counter.
- [ ] Autonomous sandbox success on several seeds with stable results across magnifications
- [ ] Explicit written approval from the team to add a scored-run path, with its own tests
- [ ] Claude spend monitored with `outputs/llm/ledger.json` (application-level cap $100 for this developer)

## D. Known blockers

1. No credentials in the development environment. Live runs must be started from the authenticated terminal.
2. Ten official tasks need analyzers that do not exist yet (TASK_COVERAGE.md).
3. Scale calibration cannot be validated without a reference structure of known pitch in the sandbox.
