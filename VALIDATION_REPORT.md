# Validation report

Date: 2026-12-17. All results come from runs in this session. Synthetic results describe this
project's **own independent synthetic SEM** (`src/microscope/sim_instrument.py`), not the
competition simulator or a real instrument.

## 1. Test suite

`python -m pytest -q` → **88 passed** (baseline before this session: 63). New suites:

| Suite | What it proves |
| --- | --- |
| `tests/test_safety.py` (16) | Using the real `semtwin.Client` with an intercepting transport: scored start, feedback, register, restart, unknown routes, foreign-session reads, writes and closes, submit, give-up, auto procedures, non-allowlisted controls and over-long waits are **never transmitted**. The sandbox quota holds and refused creations don't consume it. The production client factory is always guarded. Budget reserve and conservative accounting work. An ambiguous write is reconciled from state and never resent. |
| `tests/test_workflow.py` (9) | Band analyzer recovers unequal gaps and two width populations against truth. Decisions reject ambiguous definitions and blurred frames. The focus metric peaks at true focus. Spec validation and challenge parsing work. Advisor cost ledger, refusal fallback and cap behave. A full end-to-end autonomous run passes, and an advisor cannot inject values. |

No test mocks a missing implementation. The two pre-existing sensitivity tests monkeypatch the
analyzer to test perturbation geometry only. The real `periodic.py` now exists and is exercised by
`--mode saved`.

## 2. Offline autonomous benchmark (8 seeds)

Command: `python -m src.benchmark --seeds 1 2 4 6 7 9 10 12`.
Output: `outputs/benchmark/benchmark_20261217T113108_098023Z/`.

Each seed has random geometry, ±6° orientation around 0° or 90°, unequal gaps (ratio 1.6–2.4),
50 % chance of unequal electrode widths, a random surface height, random astigmatism, shot noise
and streak noise. It starts defocused by about 1.2 mm at 300×, mirroring the real sandbox start.

| Quantity / selector | Accepted | Max abs. error of accepted | Accepted outside ±2 % | Rejection reasons |
| --- | --- | --- | --- | --- |
| unit_period / auto | **8/8** | **0.009 %** | 0 | — |
| gap / max | 7/8 | 0.13 % | 0 | internal U > tol (1) |
| width / all | 3/8 | 0.14 % | 0 | edge-definition sensitivity 2.4–2.5 % (2); internal U > tol (3) |
| width / auto | 2/8 | 0.14 % | 0 | two width populations, definition ambiguous (5); internal U > tol (1) |
| gap / min | 0/8 | — | 0 | edge-definition sensitivity 2.1–3.5 % |

Workflow completion: 8/8. Maximum conservative action count: 97 of 180. Maximum wall time: 46 s
(dominated by local rendering).

**Reading these results.**
- **No false accepts.** All 20 accepted values are within 0.15 % of truth.
- **The gate is conservative.** Candidate values for rejected cases were also accurate: every gap/min candidate was within 0.3 %. Rejection comes from edge-definition sensitivity: the threshold and erf estimators read about 0.5 px wider per band than the max-gradient estimator. Two effects cause this. First, SE edge brightening places a bright rim inside each edge. Second, linear interpolation across an undersampled step is biased (fitted erf σ was 0.15–0.45 px). On narrow gaps this exceeds the 2 % tolerance. It is reported as a definition ambiguity, not hidden.
- Max gradient was chosen as the primary edge definition because it is independent of plateau and rim amplitude and had the lowest bias on synthetic edges, within about 0.05 px of truth in direct tests.
- Unit period is edge-bias-free, which is why it is the most robust quantity.

## 3. Real sandbox frame (saved, 2026-12-15)

`python main.py --mode measure --image data/raw/sandbox_20261215T170538_213141Z.png --quantity width`

- The horizontal grating is selected correctly and all bands are located.
- **Rejected** with six explicit reasons: edges too broad, no repeat unit, edge-definition sensitivity 25 %, along-band variation, band-to-band variation, and U > tol.
- Root cause, from the readouts: focus 11.2 mm against stage WD 10.0 mm (DoF ≈ 98 µm), 300× survey magnification (pixel 413 nm), and heavy streak noise. The pipeline refuses to force a number, as required.
- Earlier numerical estimates from this frame are diagnostic only and are not used anywhere.

## 4. Live sandbox

**Not demonstrated in this session**: `SEMTWIN_URL`/`SEMTWIN_KEY` were not set and `.env` is not
read by design. Command to run: `python main.py --mode sandbox-run --specimen mems --quantity width`.
Unverified assumptions it will exercise:
- control keys `stageX`, `stageY`, `stigX`, `stigY` (checked at runtime against `schema()`, with a clear abort if missing)
- stage sign convention (calibrated automatically on the first move)
- a `DoF ≈ …` lens-panel readout (falls back to field width otherwise)

## 5. Claude advisor

The integration is implemented and tested with a fake client only. No live call was made: no
API key was available. **Application-level Claude spend this session: $0.00** (ledger:
`outputs/llm/ledger.json`, created on first live call). Pricing in the ledger is $4 / $20 per
MTok in/out for `claude-opus-5-5`, $0.20 cache read, cache write estimated at 1.25× input.
Claude Code session usage is separate and not tracked by the application.

## 6. Concepts and limits

| Concept | How it is reported |
| --- | --- |
| Accuracy | `accuracy_validated: false`. Not established: no reference of known dimension was measured. |
| Precision | `precision_rel`: spread across 5 strips along the bands, in one frame |
| Repeatability | `repeatability_rel`: spread across 2 consecutive frames (same position, no re-navigation) |
| Resolution | pixel size, edge 10–90 % width, pixels across the narrowest feature |
| Method agreement | `method_agreement_rel`: max deviation of threshold, erf and contour from max gradient |
| Uncertainty | internal k=2 combination of precision, edge definition, between-frame and an assumed 0.1 px floor. **Excludes instrument scale calibration.** |

Acceptance thresholds (2 % tolerance → precision ≤ 1 %, method agreement ≤ 2 %, internal
U(k=2) ≤ 2 %, ≥ 8 px per feature, edge 10–90 ≤ 0.35 × feature) are engineering choices, not
certified limits. The "confidence" field from the advisor is a qualitative label, not a probability.
