# Progress — 2026-12-17

## Final MEMS status (live, seed 101)

| Task | Result |
| --- | --- |
| Pitch | Internally accepted, 16.9657 µm, U 0.23 % |
| Width | Internally accepted, 3.9763 µm, U 1.17 % (1449×, 2° scan dither) |
| Gap | Rejected: internal U 4.77 %, definition agreement 3.74 % (limit 3 %) |

- **Beam-energy experiment (gap only):**
  - 5 kV was applied and edge blur fell by 23 %, with no charging.
  - The change was reverted by an absolute saturation rule. That rule was badly designed: the 15 kV baseline frame is itself 4.3 % clipped.
  - No gap was measured at 5 kV. A model-based estimate (not a measured result) puts the U near 3.9 %, which would still fail.
- **Decision:** the limitation is documented and we are moving on.
- **Known limitations:**
  - 4.3 % clipped rims; saturation is not a validation gate.
  - The scale is not validated; there is a 0.25 % magnification drift.
- **Tests:** 147 offline tests pass.

Details: VALIDATION_REPORT §000000.

## Width / narrow gap optimisation (offline-tested before the live runs)

- **Edge definition:** the plateau definition was rejected by a physical-consistency test on live frames.
- **Grid lock:** found on live frames; a measured `pixel_grid_quantisation` term was added.
- **Dithering:** verified, reversible 2° scan-rotation dithering for width and gap tasks only.
- **Angle:** sub-0.01° angle refinement.
- **Zoom:** width/gap zoom of ≈ 1440×, with the comb overlap kept inside the field.
- **Offline result:** narrow gap accepted on 2/2 point-sampled synthetic runs (true error −1.7 % and −1.0 %).
- **Live pitch:** still accepted on every saved live frame.

Details: VALIDATION_REPORT §00000.

## Live MEMS pitch accepted (seed 101)

**Live pitch run `sandbox_run_20261217T165235_662937Z` (seed 101, 45 actions): accepted, 16.966 µm, internal U (k=2) 0.23 %.** The right comb was identified by connectivity (moving = L, attached to the perforated shuttle). Zoom was 300× → 637× (finger 21 px). Three fresh frames agree to 0.008 %; autocorrelation, Fourier and moving vs fixed agree to ≤ 0.13 %; all 12 checks pass. Across magnifications the pitch drifts monotonically: 17.008 µm (397×, saved), 16.980 (545×), 16.966 (637×), a 0.25 % spread. This is consistent with a magnification-dependent scale. It is not in the internal U, the scale is unverified, and accuracy is not validated.

## Update after the seed-101 live runs (comb selected, still rejected)

The comb was selected this time but measured wrongly:
- the whole frame (anchor + comb + perforated shuttle) was measured;
- each moving/fixed pair merged into one band, because a 3 px narrow gap between rimmed fingers
  looks like a finger's dim interior.

Details are in VALIDATION_REPORT.md §000.

| Item | Evidence |
| --- | --- |
| Finger overlap located from the fingers' own extents; fingers labelled by attachment side (connectivity, not periodicity) | `src/measurement/comb.py`; 108/108 saved live frame/box variants |
| Moving fingers = attached to the perforated shuttle (etch holes) | correct side on every saved frame, both combs |
| Width/gap/pitch measured only inside the overlap, with bands from connectivity; k = 2 verified by L/R alternation | `analyze_comb`, `choose_analysis` |
| Pitch: Theil–Sen same-type centre fit plus autocorrelation, Fourier and moving-vs-fixed cross-checks (new gates) | pixel-quantised live edges no longer bias the pitch |
| Zoom in while comb fingers are not separated | `plan_zoom(expected_k=2)` |
| Reprocessor handles second-target frames and writes overlays | `outputs/runs/<run>/reprocess/` |
| 10 regression tests: synthetic rimmed comb, merged pairs, folded spring, quantisation, gates, optional live-frame consistency | `tests/test_comb_connectivity.py` |

- Tests: 109 → **119 passing**.
- Saved live pitch frames (397×), reprocessed offline: **accepted, 17.008 µm, internal U 0.37 %**.
  Independent estimators agree to ≤ 0.08 %. The result at 545× differs by 0.13–0.17 % (scale
  calibration, not in U).
- Synthetic regression (seeds 1–6, official specs, `outputs/benchmark/benchmark_20261217T165035_412242Z`): pitch 6/6 (max error 0.019 %), gap 6/6 (≤ 0.31 %), width 2/6 (≤ 0.11 %; the other 4 have two finger widths, ambiguous by design); 0 accepted outside tolerance; ≤ 94 actions. Synthetic truth comes from this project's own simulator, not the competition one.
- Width and gap remain correctly rejected on the saved frames: the narrow gap is 3.2–3.6 px.
  The edge-definition systematic is ≈ 9 % (width) and 40–50 % (narrow gap), unresolved.

Width and gap are not yet demonstrated live.

## Update after three live runs with official MEMS specs (all rejected)

The three runs (width, gap, pitch; same default specimen) all measured the **folded spring**. The
stub advisor broke a tie between the two combs by raw score and picked the spring. Width + gap =
pitch followed from the spring's single band type. Details are in VALIDATION_REPORT.md §00.

| Item | Evidence |
| --- | --- |
| Advisor limited to tied top candidates; stub follows the deterministic rank | replay on the saved live survey selects the right comb |
| Task-structure check (k = 2 for comb tasks) and reselect-next-candidate recovery | saved spring frames now rejected for the right reason |
| Two-stage, quality-driven, quantity-specific zoom with tracking, ROI focus, final-mag stigmation, lost-target recovery | `src/agent/workflow.py` |
| Robust (MAD) band and strip aggregation, outlier counts, robust narrowest feature | `src/measurement/electrodes.py` |
| Edge-definition systematic reported separately (`definition_limited`) | live spring: ±136 nm per edge |
| Offline reprocessing tool for saved live runs | `python -m src.agent.reprocess <run>` |
| Regression tests for the live failure modes | `tests/test_live_regressions.py` |

- Tests: 101 → **109 passing**.
- 16-seed benchmark, official specs: pitch 15/16 (≤ 0.016 %), gap 15/16 (≤ 0.35 %), width 6/6 single-width seeds (≤ 0.14 %); zero false accepts.
- Actions: 42–91. Soft cap 120, hard usable 153.

**Still not demonstrated: an accepted live measurement.** Next commands are in SUBMISSION_CHECKLIST.md §B.

## Earlier on 2026-12-17

## Update after the first live sandbox run (budget abort)

The live run (`outputs/runs/sandbox_run_20261217T114404_508578Z`) aborted at 153/180 actions
with no measurement. Root causes and fixes are in VALIDATION_REPORT.md section 0. In short:
- wrong target (folded spring instead of comb)
- twin-rim beams split into narrow bands
- unbounded fixed-grid focus and stigmation sweeps
- 9.4× reacquire zoom that repeated the full optimisation
- wrong default stage signs

| Item | Evidence |
| --- | --- |
| Bounded early-stopping focus and stigmation searches that check the reserve before every frame | `src/control/optics.py`, `tests/test_optimization.py` |
| Band-pass sharpness, monotonic away from focus | live frames: 2.5 defocused vs 62.7 focused |
| Comb-vs-spring selection: 40 seeds, sub-harmonic retry, tile merge, rank by score × √repeats | live survey frame: comb ranks first |
| Twin-rim merge; rim-aware outer-flank edges; plateau definition reported as a systematic | live beams: 3 whole bands, methods within 1 % |
| Official specs: all 16 parsed from `official_challenges.json`; MEMS pitch → unit period, gap → min; tolerance from the brief; `--task-id` | TASK_COVERAGE.md |
| `--accounting documented` (official docs); conservative stays the default; reserve unchanged | `src/microscope/budget.py` |
| Synthetic SEM: rim contrast, decoy spring, documented stage convention | `src/microscope/sim_instrument.py` |

Action budget, conservative accounting:
- live run (old workflow): 153 and aborted
- offline benchmark: max 97 before, max **49** now
- worst case from the caps: **95**

Tests 88 → **101 passing**. Benchmark: gap/min 0/8 → 8/8, width/all 3/8 → 6/8, zero false accepts.

**Not yet demonstrated:** a successful live measurement. The next live command is in
SUBMISSION_CHECKLIST.md section B.

## Earlier on 2026-12-17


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

1. **Successful live sandbox measurement not demonstrated.** One live run (old workflow) aborted on budget. The optimised workflow needs a new live run from the authenticated terminal.
2. All 16 official task specs are now known (`official_challenges.json`). Ten are not executable by the band recipe (see TASK_COVERAGE.md).
3. **Scale calibration** is unverified without a known-pitch reference in the sandbox.
4. The edge definition on rim-dominated SE profiles (outer flank vs plateau) is unvalidated against a reference. It is reported as a systematic offset.
5. Video, written summary and the commit are not done.

## Next steps (in order)

1. From the authenticated terminal: `python main.py --mode sandbox-run --challenge-json official_challenges.json --task-id um-mems-width`, then gap and pitch, on 3–5 sandbox seeds.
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
| 10 non-band official tasks (pad, circles, ratios, tilt height, indexed ASIC bands) | NOT IMPLEMENTED (specs known) |

1. **Software implementation readiness:** high for the periodic-band family. Safety, budget, workflow, measurement, decision, evidence and advisor are implemented and tested offline.
2. **Sandbox demonstration readiness:** ready to run, not demonstrated. The command exists and fails safely without credentials. Live conventions are unverified.
3. **Scientific measurement validation:** partial. Zero false accepts and ≤0.15 % error on 20 accepted synthetic cases, but synthetic only. The real saved frame is correctly rejected. Accuracy against a reference is not established.
4. **Official competition execution readiness:** **not ready, and disabled by design.** Scored operations are unreachable. Passing unit tests does not demonstrate competition readiness.
