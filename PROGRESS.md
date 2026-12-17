# Progress — 2026-12-17 session

## Done this session

| Priority | Item | Evidence |
| --- | --- | --- |
| P0 | HTTP-layer sandbox allowlist, session ownership, quota; installed in every live client | `src/microscope/guard.py`, 16 tests in `tests/test_safety.py` |
| P0 | Central BudgetGuard: wall, simulated and server time; conservative actions; HTTP and LLM spend; reserve | `src/microscope/budget.py` |
| P0 | Schema-validated, budgeted session; no blind retry of writes after ambiguous failures | `src/microscope/session.py` |
| P1 | Autonomous workflow: inspect → survey → coarse focus → candidates → select → centre (auto sign calibration) → zoom → fine focus → stigmation → refocus → fresh frames → calibration checks → measure → validate → bounded reacquire → SI result → evidence | `src/agent/workflow.py`, `--mode demo`, `--mode sandbox-run` |
| P1 | Independent offline synthetic SEM with ground truth | `src/microscope/sim_instrument.py` |
| P2 | Universal band analyzer: unit cell, populations, 3 subpixel edge methods + 2-D contour cross-check | `src/measurement/electrodes.py` |
| P2 | Decision layer with separate precision, repeatability, resolution, method agreement and internal uncertainty | `src/measurement/decision.py` |
| P3 | Validated universal TaskSpec and challenge-JSON parser; read-only discovery mode | `src/agent/spec.py`, `src/agent/offline.py` |
| P4 | Claude Opus 5.5 advisor: structured outputs, refusal fallback, cost ledger, $100 cap, untrusted-data framing | `src/agent/llm.py` |
| — | Benchmark command and report; documentation set | `src/benchmark.py`, `*.md` |

Tests: 63 → **88 passing**. Application-level Claude spend: **$0.00**.

## Remaining blockers

1. **Live sandbox run not demonstrated.** No `SEMTWIN_*` credentials in this environment, and `.env` is intentionally not read.
2. **Official task discovery not run** for the same reason. Thirteen of the 16 task specs are unknown locally.
3. **Scale calibration** is unverified without a known-pitch reference in the sandbox.
4. Narrow-gap measurements are conservatively rejected on synthetic data (edge-definition sensitivity above 2 %).
5. Video, written summary and the commit are not done.

## Next steps (in order)

1. With credentials: `python main.py --mode discover`, then `python main.py --mode sandbox-run --specimen mems --quantity width` on 3–5 sandbox seeds.
2. Fix any schema or convention mismatch the live run reveals (control names, DoF text, clock mode).
3. Confirm each MEMS task's exact definition (which gap or pitch) from the official text and set `--selector` via `--challenge-json`.
4. Record the demo (DEMO_SCRIPT.md), write the summary, commit.

## Final readiness assessment

| Family | Status |
| --- | --- |
| Periodic bands: unit period | IMPLEMENTED BUT PARTIALLY VALIDATED |
| Periodic bands: width | IMPLEMENTED BUT PARTIALLY VALIDATED |
| Periodic bands: gap (largest / smallest) | IMPLEMENTED BUT PARTIALLY VALIDATED (smallest gap conservatively rejected on synthetic data) |
| Periodic bands: adjacent spacing | IMPLEMENTED BUT PARTIALLY VALIDATED |
| Isolated line, circle diameter, pair distance (legacy mock only) | EXPERIMENTAL |
| 2-D lattice, angle, count/area, height | NOT IMPLEMENTED |
| 13 undiscovered official tasks | BLOCKED (discovery needs credentials) |

1. **Software implementation readiness:** high for the periodic-band family. Safety, budget, workflow, measurement, decision, evidence and advisor are implemented and tested offline.
2. **Sandbox demonstration readiness:** ready to run, not demonstrated. The command exists and fails safely without credentials. Live conventions are unverified.
3. **Scientific measurement validation:** partial. Zero false accepts and ≤0.15 % error on 20 accepted synthetic cases, but synthetic only. The real saved frame is correctly rejected. Accuracy against a reference is not established.
4. **Official competition execution readiness:** **not ready, and disabled by design.** Scored operations are unreachable. Passing unit tests does not demonstrate competition readiness.
