# Submission and execution-readiness checklist

Official (scored) execution is **disabled** in this codebase. The guard has no allowlisted route
for start, submit, give-up or restart. Enabling scored runs would need a separate, explicit team
decision and a code change with its own review. The checklist below prepares for that decision
but does not make it.

## A. Hackathon deliverables

| Item | Status |
| --- | --- |
| Code on branch `feature/priash-ai` | Working tree updated; not yet committed |
| README with reproducible commands | Done |
| ~2-minute video | **Not recorded.** Script and shot list in DEMO_SCRIPT.md |
| 1–2 page summary | Not written; draw on VALIDATION_REPORT.md and TASK_COVERAGE.md |
| Submission form | Not done (deadline per previous notes: 17 Dec 2026, 23:59 EST) |

## B. Before any live sandbox run

- [ ] `SEMTWIN_URL` and `SEMTWIN_KEY` set in the shell environment (never in code, never from `.env`)
- [ ] `python -m pytest -q` passes, including `tests/test_safety.py`
- [ ] No viewer tab open on the competition server
- [ ] Run `python main.py --mode sandbox-run --specimen mems --quantity width`
- [ ] Inspect `result.json` → `phases`, `budget`, `measurement.reasons`; inspect the overlay
- [ ] Repeat on 3–5 sandbox seeds (`--sandbox-seed N`), then two magnifications (scale check)
- [ ] Record outcomes in VALIDATION_REPORT.md section 4

## C. Before any scored run (team decision, not part of this work)

- [ ] Read-only discovery done (`--mode discover`); every task's `answer_format`, `budget`, `timing`, `clock`, `locked` reviewed
- [ ] The requested definition (which width, which gap, which pitch) confirmed from the official text for each task
- [ ] Action accounting confirmed against server `run.actions_used` (BudgetGuard currently counts conservatively: per key and per wait)
- [ ] Autonomous sandbox success on several seeds with stable results across magnifications
- [ ] Explicit written approval from the team to add a scored-run path, with its own tests
- [ ] Claude spend monitored with `outputs/llm/ledger.json` (application-level cap $100 for this developer)

## D. Known blockers

1. No credentials in the development environment, so sandbox demonstration and discovery are pending.
2. The 13 non-MEMS official task specifications are unknown locally.
3. Scale calibration cannot be validated without a reference structure of known pitch in the sandbox.
