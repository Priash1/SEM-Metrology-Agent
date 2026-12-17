# Validation report

Date: 2026-12-17 (updated after the first live sandbox run). All results come from runs on this date. Synthetic results describe this
project's **own independent synthetic SEM** (`src/microscope/sim_instrument.py`), not the
competition simulator or a real instrument.

## 000000. Final live MEMS status (seed 101, 2026-12-17)

| Task | Run | Status | Value | Internal U (k=2) | Actions |
| --- | --- | --- | --- | --- | --- |
| um-mems-pitch | `sandbox_run_20261217T165235_662937Z` | **internally accepted** | 16.9657 µm | 0.23 % | 45 |
| um-mems-width | `sandbox_run_20261217T173710_912506Z` | **internally accepted** | 3.9763 µm | 1.17 % | 55 |
| um-mems-gap | `sandbox_run_20261217T181005_904383Z` (latest) | **rejected** | candidate 0.8728 µm | 4.77 % (limit 3 %) | 77 |

"Internally accepted" means that every validation check passed. It does not mean accuracy has been validated: the instrument scale is not checked against a reference, and the internal U does not prove accuracy.

**Width run (1449×, 2° scan dither).**
- Dithering removed the grid lock: effective lock 0.05, down from about 1.0 on undithered frames.
- The three frames agree within 0.02 % (46.455–46.463 px).
- Threshold, gradient and area agree within 0.9 %.
- The plateau definition differs by +8.7 %. It is reported as `definition_limited` and is not in U.

**Gap rejection: root cause.**
- All runs were at 1449×; the gap is 10.2 px, so sampling passes.
- The only failing checks are:
  - `edge_definition_agreement_rel`: 3.61–4.04 % across runs (3.74 % in the latest);
  - `expanded_internal_uncertainty_rel`.
- The disagreement is a uniform per-edge offset between definitions:
  - Max-gradient edges sit about 0.17 px (≈ 15 nm) further inside the material than threshold and area edges.
  - Width + narrow gap is 56.66 px for every definition.
  - The offset is 0.75 % of the width but 3.6 % of the 0.84 µm gap.
- This offset was hidden at 637×, where grid-locked edges snapped every definition to pixel midpoints. Dithering exposed it.
- It is constant in nm and grows with SE edge blur, so neither magnification nor extra frames can remove it. Three reacquisitions gave 3.74, 4.04 and 3.61 %.

**Beam-energy experiment (latest gap run).**
- Schema check passed: `hv` {1000–30000 V}, readout 15000 V.
- 5 kV was applied, followed by a refocus and stigmation check.
- Edge blur σ fell from 1.22 to 0.94 px (**−23 %**). There was no charging and no touch alarm. Sharpness dropped from 72 to 33 (lower SE contrast/SNR).
- The change was **reverted**: the absolute saturation criterion (0.53 % > 0.5 %) fired. That criterion was badly designed, because the 15 kV baseline frame is itself 4.27 % saturated. A relative rule ("not worse than baseline") would have kept 5 kV.
- **Estimate, not a measurement:** no gap was measured at 5 kV. If kept, the projected result at 5 kV would still fail: the definition offset scales with blur, giving agreement ≈ 2.9 % and expanded U ≈ 3.9 % > 3 %. Passing would need roughly 45 % less blur (≈ 8 nm per edge). The 5 kV frames were not saved, so this projection cannot be verified offline.
- **Conclusion:** the 3 % narrow gap is limited by SE-rim edge definition at this instrument blur. The rejection is correct. Thresholds are unchanged.

**Saturation, clipping and calibration limitations (apply to the accepted width as well).**
- 4.2–4.3 % of pixels in every 1449× live frame are clipped at 65535 (bright rims). `calibration_checks.saturation_ok` = false in the width and gap runs.
- `decide` does not gate on saturation, so the width was accepted with clipped rims.
- Clipping the saved gap frame further shifts the gap from 9.85 to 9.01 px and makes the definitions agree artificially. Clipping is therefore an uncontrolled bias, and must never be used as a "fix".
- **Not done (future work):** a relative saturation rule in the beam step, lower contrast to avoid clipping, and saturation as a validation gate (this would be a tightening).
- The scale is not validated against a reference: `scale_validated_against_reference` = false. The pitch drifts by 0.25 % between 397× and 637×.

**Offline tests:** 147 passed (`python -m pytest -q`), including:
- `tests/test_width_gap.py` (10 tests);
- `tests/test_beam_energy.py` (18 tests): `hv` schema checks, the bounded guard policy, the reacquire stop, and beam-step keep and revert.

## 00000. Width / narrow gap: findings and changes (offline; not yet run live)

**Status (superseded by §000000):** this section records the offline-tested state before the width and gap live runs. Every saved live frame (397–637×) is still correctly rejected for width and gap. The reason is sampling: the narrow gap is only 2.8–4.1 px, and the gate needs 8 px. Pitch is unchanged and still accepted on every saved live frame (U 0.27–0.41 %).

**1. Edge definition and SE edge brightening.**
- Live finger profiles have a bright rim inside the material (trench ≈ 20, interior ≈ 70, rim ≈ 180–195, in 8-bit units).
- A physical-consistency test now runs on every edge. It asks whether an edge lies more than 0.25 px beyond the outermost sample that is above trench level.
- Results on live frames:
  - The 50 %-of-plateau definition fails this test for 50–88 % of edges.
  - The threshold, gradient, erf and area definitions fail for 0 %.
- The plateau definition is therefore set aside as contradicted by the data (`rejected_definitions`). Its offset is still reported.
- Most of the earlier "≈ 9 % width / 40–50 % gap systematic" came from this inconsistent definition.
- The remaining spread between consistent definitions is about 0.3–0.9 px per gap. It stays in the `edge_definition_agreement_rel` gate.
- On clean synthetic data the test never fires (`test_consistency_rule_does_not_reject_on_clean_synthetic`). It can only falsify a definition; it never picks one.

**2. The live frames are grid-locked.**
- Within one live frame, all edges of one polarity share the same sub-pixel phase (phase concentration R = 0.88–0.99). So averaging along a finger does not reduce quantisation.
- As a result, widths take two values 1 px apart, and each edge carries up to ±1 px of quantisation error.
- A new uncertainty component, `pixel_grid_quantisation`, follows the measured lock: 0.41 px × lock per edge pair. It is about 2 % of the width and about 10 % of the gap at 545–637×.

**3. Slanted-edge dithering (`WorkflowConfig.scan_dither_deg` = 2°; width and gap tasks only).**
- At the final magnification, the scan rotation (`srot`) is turned by 2°. The unit is inferred only from the control's own schema: radians if |max| ≤ 2π, degrees if ≥ 90. Otherwise the control is not written.
- The rotation is kept only if the finger angle, measured with the new sub-0.01° `refine_angle`, turned by 1–3°. Otherwise `srot` is reverted and the pre-rotation frame is used.
- Cost: 2 writes + 1 frame (3 actions in the worst-case bound, now 150 < 153 usable).
- Effect on a point-sampled synthetic comb:

  | | Lock | Width quantisation term |
  | --- | --- | --- |
  | Without rotation | 1.00 | 0.020 |
  | With 2° rotation | 0.06 | 0.010 |

- Dithering removes quantisation only. It does not remove the definition spread on the gap.

**4. Magnification for width and gap.**
- `plan_zoom` already aimed at 35 px across the narrowest feature, capped by ≥ 3.2 repeat units.
- New: for comb width and gap, the overlap plus the finger reach at both ends must stay within 85 % of the field along the fingers. This keeps the moving/fixed labels determinable.
- Plan factors computed from the saved live frames:

  | Run | Saved frame | Plan factor | Implied magnification | Narrow gap |
  | --- | --- | --- | --- | --- |
  | 165235 | 637× | 2.26 | ≈ 1440× | ≈ 9.2 px |
  | 160202 | 545× | 2.65 | ≈ 1440× | ≈ 9.5 px |

**5. Offline end-to-end check (point-sampled synthetic SEM, official width and gap specs).**

| Task | Seed | Final magnification | Dither (commanded → measured) | Result | Actions |
| --- | --- | --- | --- | --- | --- |
| Narrow gap | 3 | 1284× | 2° → 1.99° | accepted; true error −1.7 %, U 1.5 % | 50 |
| Narrow gap | 9 | 1433× | 2° → 1.97° | accepted; true error −1.0 %, U 0.9 % | 62 |
| Width | 3, 9 | — | — | rejected as ambiguous ("2 distinct populations") | — |

The width rejection is correct: our synthetic specimens have genuinely different widths for moving and fixed fingers.

**6. Live seed-101 expectation (not a result).**
- Area-coverage estimates from saved frames: width + narrow gap = 4.85 µm in every frame, with width ≈ 3.93–4.04 µm and gap ≈ 0.79–0.93 µm.
- The live gap may still be rejected at ≈ 1440×: a 0.5 px definition spread on a 9 px gap is about 5 %, above the 3 % tolerance. If so, that is a true limit of SE-rim edge definition, not a pipeline failure.
- Width (≈ 47 px at ≈ 1440×) is expected to pass the sampling and quantisation gates.

**Tests:** `tests/test_width_gap.py` (10 tests). They cover:
- `srot` unit inference;
- `refine_angle`;
- grid-lock detection and its removal by slant;
- that the quantisation term follows the lock;
- plateau rejection on saved live frames;
- no rejection on clean synthetic data;
- width and gap error bounds;
- the overlap-in-field zoom rule;
- pitch zoom unchanged;
- simulator `srot`.

## 0000. Live pitch accepted

**Live pitch run `sandbox_run_20261217T165235_662937Z` (seed 101, 45 actions): accepted, 16.966 µm, internal U (k=2) 0.23 %.** The right comb was identified by connectivity (moving = L, attached to the perforated shuttle). Zoom was 300× → 637× (finger 21 px). Three fresh frames agree to 0.008 %; autocorrelation, Fourier and moving vs fixed agree to ≤ 0.13 %; all 12 checks pass. Across magnifications the pitch drifts monotonically: 17.008 µm (397×, saved), 16.980 (545×), 16.966 (637×), a 0.25 % spread. This is consistent with a magnification-dependent scale. It is not in the internal U, the scale is unverified, and accuracy is not validated.

## 000. Seed-101 live runs (2026-12-17 16:00–16:07 UTC): comb identification

Runs: pitch `sandbox_run_20261217T160019_498766Z` (50 actions), gap
`…T160202_427510Z` (92), width `…T160449_112699Z` (92). All were rejected. Seed 101 is a different
specimen from the default one (4 survey candidates: two combs, two springs). This time
**the comb was selected**, but it was measured wrongly.

### What the images show (overlays inspected)

- **The measurement box was the whole frame.** Strips crossed the anchor bar, both finger sets,
  the regions with only one finger type, and the perforated shuttle (overlay
  `11_measurement_overlay.png` of each run). That gave the "irregular sequence", "outlier bands"
  and the 28–40 % edge-definition sensitivities.
- **Moving/fixed pairs merged.** The comb repeat (in the overlap) is: finger ≈ 19 px, narrow gap
  ≈ 3 px, finger ≈ 19 px, wide gap ≈ 33 px (545×, 227 nm/px). Each finger has two bright rims
  around a dim interior. The intensity segmentation merges a rim–dip–rim as one rimmed band, and
  a 3 px narrow gap between two rimmed fingers looks exactly like that. Each pair became one band,
  so k = 1 ("1 band type; the task defines 2"). Periodicity alone cannot separate these cases.
  This is reproduced on synthetic data in
  `tests/test_comb_connectivity.py::test_rimmed_narrow_gap_is_merged_by_intensity_but_split_by_connectivity`.
- **Harmonics.** At 300× the dominant Fourier period is the full unit (41 px), and at 545× it is
  also the unit; no harmonic confusion occurred once the overlap was isolated.
- **Pixel-quantised edges.** Single-finger same-type lags take the values 74.0 / 74.5 / 75.0 px
  only, and widths 17.4 px with occasional +1 px. The sandbox renders edges on the pixel grid.
  A median of single lags snaps to those values (0.6 % apparent moving-vs-fixed difference).

### Fixes (`src/measurement/comb.py`, wired into `choose_analysis`/`measure` for k = 2 tasks)

1. **Physical connectivity.** A material mask (trench = darkest Otsu class below p70, so rims are
   excluded) is built on a rectified view. Each material row's extent along the fingers is
   measured. The **overlap** is the intersection of the fingers' own extents: fixed fingers run
   anchor → tip, moving fingers tip → shuttle. Each row is labelled L/R by the end past which its
   material continues. A moving/fixed pair merged in the mask is split where the label changes.
   The comb is the longest L/R-alternating run.
2. **Moving vs fixed.** The side with closed, compact etch holes (perforated shuttle) is the
   moving side; the solid anchor is fixed. Live: right comb → moving = L, left comb → moving = R,
   on every frame.
3. **Measurement only inside the overlap.** Measurement uses the overlap columns shortened by 10 %
   at each end (tips and roots excluded) and the normal extent of the alternating finger stack.
   The band extents come from connectivity, not intensity hysteresis. k = 2 is imposed by
   connectivity and verified: the measured bands must alternate L/R (`labels_consistent`).
4. **Pitch, three independent estimators.**
   - same-type centre fit (Theil–Sen slope of centre vs index, per population; long baselines
     average the pixel quantisation);
   - autocorrelation peak of the overlap profile (no edges);
   - Fourier period (harmonic number reported).

   New gates for `unit_period`: autocorrelation agreement ≤ tol/2, moving-vs-fixed population
   agreement ≤ tol/2. No existing threshold was changed. The sampling gate for pitch uses the
   finger width: a centre is set by its own finger's two edges, and any bias at the narrow gap is
   identical for every finger of one type and cancels in the same-type difference.
5. **Zoom planning.** If the comb is not yet separated by connectivity, zoom in (bounded by the
   repeat count and the 3× step). Pitch aims for ≥ 20 px per finger. Width and gap keep the
   narrowest-feature goal, including the narrow gap.

### Offline reprocessing of the saved seed-101 frames (`python -m src.agent.reprocess <run>`)

| Saved frames | Mag | Status (pitch definition) | Pitch | Per-frame | Internal U (k=2) |
| --- | --- | --- | --- | --- | --- |
| pitch run a1 (right comb) | 397× | **accepted** | 17.0078 µm | 17.0078 / 17.0079 / 17.0088 | 0.37 % |
| pitch run a2 (right comb) | 397× | **accepted** | 17.0071 µm | 17.0071 / 17.0073 / 17.0074 | 0.37 % |
| pitch run a0 (right comb) | 300× | rejected (edge cross-check methods failed) | 17.016 µm | — | — |
| gap/width runs, right comb | 546× | accepted if the pitch definition is applied | 16.9796 µm | — | — |
| gap/width runs, left comb | 545× | accepted if the pitch definition is applied | 16.985 µm | — | — |

Pitch cross-checks on every frame:
- autocorrelation vs centre fit ≤ 0.03 %;
- Fourier vs centre fit ≤ 0.08 %;
- moving vs fixed ≤ 0.07 %;
- all edge definitions agree to ≤ 0.002 % (pitch is immune to the edge definition).

**Not covered by the internal U.** The 397× and 545× results differ by **0.13–0.17 %** (same
comb, different magnification). This is consistent with a magnification-dependent scale
calibration; the image scale has not been verified against a reference. It is well inside the 1 %
tolerance, but it is an additional systematic.

Gap and width on the same frames are **correctly rejected**: the narrow gap is only 3.2–3.6 px
(< 8 px) and edges are 1.9 px (10–90) wide. Candidates: gap 0.73 µm (right comb) / 0.82 µm (left);
width 4.06 / 3.97 µm.

Synthetic regression after these changes (seeds 1–6):

- Synthetic regression (seeds 1–6, official specs, `outputs/benchmark/benchmark_20261217T165035_412242Z`): pitch 6/6 (max error 0.019 %), gap 6/6 (≤ 0.31 %), width 2/6 (≤ 0.11 %; the other 4 have two finger widths, ambiguous by design); 0 accepted outside tolerance; ≤ 94 actions. Synthetic truth comes from this project's own simulator, not the competition one.

### Edge-definition systematic, explained

On rimmed SE profiles all edge definitions locate a level crossing on the same blurred **outer
flank**:
- gradient, threshold (and erf) sit at half the trench → rim-peak height;
- the plateau definition sits at half the trench → interior-plateau height, which is lower on the
  flank and therefore further out.

Their separation is a fraction of the edge transition width. It depends on the rim-to-interior
contrast and on the beam/focus state, so it is constant neither in nm nor in px:

| Frame | Pixel | Plateau − gradient, per edge | Edge 10–90 |
| --- | --- | --- | --- |
| 397× | 312 nm | 0.66 px ≈ 204 nm | 1.85 px |
| 545× right comb | 227 nm | 0.81 px ≈ 184 nm | 1.95 px |
| 545× left comb | 228 nm | 0.78 px ≈ 176 nm | 1.93 px |
| earlier spring, 1503× (§00) | — | 136 nm | — |
| earlier spring, 300× (step model, not rim) | — | 40 nm | — |

Effect on each quantity:
- **Pitch:** cancels.
- **Width:** ≈ 9 % (4 µm finger).
- **Narrow gap:** 40–50 % (0.7–0.8 µm).

Which definition the reference uses is unknown. Width and gap are therefore reported as
`definition_limited` and cannot be claimed to 2 % / 3 % regardless of the internal uncertainty.

The two combs give widths 2.4 % apart and narrow gaps 12 % apart, but width + narrow gap agrees to
0.1 % and the pitch to 0.04 %. That is the signature of edge placement (rim overlap in a 3 px gap
and pixel quantisation), not of different geometry.

## 00. Live sandbox runs 2026-12-17, official MEMS specs: why all three were rejected

Runs (soimems, sandbox, no seed):

| Task | Run | Candidate | Actions |
| --- | --- | --- | --- |
| width | `outputs/runs/sandbox_run_20261217T130921_053095Z` | 2.5503 µm | 49 |
| gap | `outputs/runs/sandbox_run_20261217T131044_284565Z` | 6.4447 µm | 49 |
| pitch | `outputs/runs/sandbox_run_20261217T131150_954469Z` | 8.9960 µm | 49 |

All three completed and all three were rejected.

**The specimen geometry was the same in all three runs.** No seed was given, and the three runs
are identical up to the measurement: the same survey frame, the same candidate scores, the same
stage moves, focus and stigmation values, and the same final magnification (1503×, pixel 82.5 nm).

### Root causes
1. **Wrong structure in all three runs: the folded spring, not the comb.**
   - The survey found three candidates: spring (rank 3.62), right comb (6.19) and left comb (5.79).
   - The two combs were within the 0.8 ambiguity ratio of each other, so the advisor was consulted. It received *every* candidate. The deterministic stub advisor picks by raw periodicity score, and the spring has the highest raw score (1.61 vs 1.11).
   - The phase log shows `"advisor: deterministic: highest periodicity score"` with candidate 0.
   - Offline this never triggered: the synthetic SEM had one comb, so there was no tie, and the benchmark ran without the advisor.
2. **Width + gap = pitch is a consequence of cause 1, not a pitch formula error.**
   - The spring has one band type (k = 1), so its repeat unit is one beam plus one gap: 2.5503 + 6.4447 = 8.9950 µm ≈ 8.9960 µm.
   - On an interdigitated comb (k = 2), the pitch is computed as the centre lag between same-type fingers (two bands apart), as the official definition requires ("skip the fixed finger").
3. **"Too few pixels" (1.67 px) and "edges too broad" were spurious.** The narrowest feature was the raw minimum over all bands, set by one irregular band where a beam joins the spring's U-turn. The robust population medians were 30.9 px (beam) and 78.1 px (gap).
4. **"Bands differ strongly" and "estimates vary along the bands"** came from the same junction band and strips crossing the U-turn. Band and strip statistics were not robust to outliers.
5. **Reacquisition did not change magnification.** Attempts 0 and 1 suggested only `reacquire` (new frames). `zoom_in` appeared only on the last attempt, so the run stopped at 49 actions with budget left.
6. **Double rims were segmented correctly.** Each spring beam became one band of about 31 px, with rim-aware edges agreeing within 1 %. Target tracking after magnification was correct, but for the wrong target.

### Live comb geometry (from the saved 300× survey; diagnostic only, not a result)
- Fixed finger, narrow gap, moving finger, wide gap.
- Fingers about 8 px (≈ 3.3 µm), each a bright rim pair around a dim interior that does not reach the background.
- Narrow gap about 5 px (≈ 2 µm), wide gap about 22 px (≈ 9 µm), so the repeat is about 43 px (≈ 18 µm).
- The dominant Fourier period (14.5 px) is the third harmonic.
- At 300× the narrow gap is blurred above the background and finger pairs merge. The comb therefore cannot be measured at survey magnification and must be zoomed.

### Offline reanalysis of the saved live frames (current code, `python -m src.agent.reprocess <run>`)
| Run | New selection on the saved survey | Saved final frames (spring, 3 attempts) |
| --- | --- | --- |
| width | candidate 1 (right comb); old choice was 0 (spring) | all **rejected**: "Repeat unit has 1 band type; the task defines 2". Candidates 2.551–2.554 µm. Plateau-definition offset +10.5 to +10.7 %. |
| gap | candidate 1 | all **rejected** (same reason). Candidates 6.440–6.444 µm. Plateau offset −4.2 %. |
| pitch | candidate 1 | all **rejected** (same reason). Candidates 8.993–8.998 µm. Plateau offset < 0.04 %. |

Without the structure check, the robust statistics would have accepted the spring measurements. The check comes from the official definitions (moving and fixed fingers, two gaps beside a moving finger, a finger on the comb). It turns that task-level false accept into a rejection.

### Fixes (offline-tested; not yet run live)

**Selection**
- The advisor may only choose among near-tied top candidates and sees the deterministic rank. The stub follows the rank. The live spring can no longer be chosen. Tests: `tests/test_live_regressions.py`.

**Task-structure check**
- The spec records the repeat structure the task defines (`bands_per_unit = 2` for the three MEMS comb tasks, parsed from the brief).
- The decision rejects a mismatching repeat. `k < 2` means the wrong structure: the agent returns to the saved survey view and tries the next candidate (once). `k > 2` means merged bands: the agent zooms.

**Adaptive acquisition**
- Intermediate zoom (dominant Fourier period → about 40 px), then up to 2 quality-driven zoom steps (≤ 3× each) planned from the measured repeat unit and narrowest population.
- Quantity-specific goals:

  | Quantity | Min repeats | Feature goal |
  | --- | --- | --- |
  | pitch | ≥ 3.5 | 20 px |
  | width / gap | ≥ 3.2 (≥ 6 complete bands) | 35 px |

- Each step re-tracks the target. A zoom on a centred target uses the full field instead of steering towards an unmatched harmonic tile.
- Focus is scored on the target ROI. Stigmation runs once at the final magnification on the full frame: a 1-D band ROI cannot separate defocus from astigmatism.
- Retries come from the analysis (zoom plan, or focus-only re-optimisation). 3 fresh frames per attempt.
- Recovery when the target leaves the field: zoom out 3×, re-find by orientation and position, return (once).

**Robust measurement**
- 7 strips. Band and strip statistics reject outliers beyond 3.5 robust SD (1.4826 MAD), with counts reported.
- New check: at most 25 % of bands may be excluded as outliers.
- The narrowest feature is the narrowest population median; the raw minimum is reported too.

**Systematic reporting**
- `definition_systematic_rel`, `expanded_k2_with_definition_rel` and `definition_limited` in every result.

**Budget**
- A soft cap of 120 conservative actions applies to optional phases (planned zoom, reacquire). The 15 % hard reserve is unchanged.
- Structural worst case from the caps: 147 (< 153 usable).

**Synthetic SEM, harder** (to reproduce the live failure modes)
- A twin comb (rank tie), wide/narrow gap ratios up to 5 (live ≈ 4.5), 0.4 µm rims.
- The benchmark now uses the stub advisor, as the CLI does. That path hid the live bug.

### The 9.8–10.6 % edge-definition difference
On the spring beams at 1503×, the plateau-referenced edges move each edge outward by the same amount:

| Quantity | Change | Per edge |
| --- | --- | --- |
| width | +3.3 px | 1.65 px (≈ 136 nm) |
| gap | −3.3 px | 1.65 px (≈ 136 nm) |
| pitch | ≈ 0 | cancels |

The same comparison at 300× (rims unresolved, step-like edges) gives 0.10 px (≈ 40 nm). So the offset is neither constant in nm nor in pixels. It belongs to the resolved SE edge rim and is a genuine definition question that these images cannot settle.

For the live comb, ±136 nm per edge corresponds to about 8 % of a 3.3 µm finger and about 14 % of the 2 µm narrow gap. Both are far above the 2 % and 3 % tolerances. Pitch is immune.

Every result now reports this as `uncertainty.definition_systematic_rel`, `expanded_k2_with_definition_rel` and `definition_limited`. The systematic is not part of the acceptance gate (that would reject every width and gap) and is never presented as accuracy.

## 0. Live sandbox run 2026-12-17 (old workflow): root cause of the budget abort

Evidence: `outputs/runs/sandbox_run_20261217T114404_508578Z`. Specimen soimems; the default
rehearsal spec was used, not the official one.

The run aborted with `BudgetExceeded` before `set:stigX` at 153 of the 180 actions (the usable
limit is 153 after the 15 % reserve). Totals: 78 writes, 73 waits, 237 HTTP requests, wall 131.6 s,
simulated 115.2 s, $0 Claude. No measurement was produced.

| Phase | Actions | Cause |
| --- | --- | --- |
| Coarse focus | 16 | Fixed 7-point grid. The peak was exactly at the stage-WD prior (10.0 mm), so 3 frames were enough. |
| Centring | 8 | A capped first move and a sign calibration were needed only because the default signs were wrong. |
| Optimise | 83 | The fine focus at DoF/2 was flat (astigmatism dominated). The stigY probe was 0.08, but the optimum was 0.38, so it took three extensions. stigX used 11 frames for a 2 % gain. The whole sequence was repeated. |
| Measure | 1 | The **wrong target**: comb seeds failed the phase-support test and only the top 12 seeds were tried, so the 5-period folded spring won. Twin-rim beams were split into narrow "bands". |
| Reacquire | 44 → abort | The zoom jumped 9.4× (1501→14120×) because of the split-rim "feature" size. It then re-ran the full optimise, including stigmation. |

Conservative accounting charged one action per wait, which explains the 73 wait actions.

### Fixes (all offline-tested; not yet run live)
- **Target selection.**
  - The detector tries 40 de-duplicated seeds and retries the 2× sub-harmonic.
  - It keeps sparse-line tiles with ≥ 8 repeats and merges adjacent tiles.
  - Candidates are ranked by score × √(repeats along the normal).
  - On the saved live survey the comb now ranks 6.44 against 3.64 for the spring.
- **Segmentation.**
  - Twin bright rims around a dim interior are merged into one band. On the saved live final frame, the three spring beams are now 3 bands of about 31.7 px each.
  - Edges are rim-aware: on rim-dominated profiles, threshold and erf use the outer flank (trough → rim peak), consistent with max gradient. The live beams then agree within 1 % (32.04 / 31.72 / 31.70 px).
  - The plateau-referenced definition (34.84 px, +9.8 %) is reported as `alternative_definition_offsets_rel`. It is an unvalidated systematic and does not gate.
- **Sharpness metric.**
  - Absolute band-pass (difference-of-Gaussians) energy.
  - The old variance-normalised score rose again beyond about 3 DoF from focus, because noise dominates once the signal is blurred away. That breaks any early-stopping search.
  - On the live frames, defocused vs focused scores are 2.5 vs 62.7, and two repeat frames agree within 0.1 %.
- **Bounded early-stopping searches** (`peak_search`).
  - Reuses the score of the frame already taken.
  - Probes one side, probes the other only if needed, marches only while the score improves, then fits a parabola through the three bracketing points.
  - Caps: coarse 7, fine 4, stig 4 per axis, refocus 3.
  - Coarse focus starts at the stage-WD prior and widens its step on a flat score floor.
  - The stigmation probe is 15 % of the half-range, growing 1.5× per march step. Gains under 3 % are discarded.
  - Stigmation runs only after fine focus and only if affordable. Refocus runs only if stigmation gained more than 10 %.
  - Every frame first checks that the actions for the mandatory end (final frames plus one write) remain available.
- **Navigation.**
  - Stage signs follow the official semtwin documentation (−1, −1) and are still verified from the observed shift.
  - Full first move, at most 2 centring moves, at most 1 after zooming.
- **Reacquire.**
  - Zoom is capped at 2×.
  - Focus-only re-optimisation; stigmation does not depend on magnification.
  - Runs only if affordable.
- **Accounting.** Conservative stays the default. `--accounting documented` follows the official docs ("time, beam dose and number of writes count"): written keys count, waits cost time only. A server-reported counter always wins if larger. The reserve fraction is unchanged.
- **Worst-case bound from the caps** (`worst_case_actions`): **95** conservative and **46** documented, against 153 usable. It is enforced by a test to stay below 120.

## 1. Test suite

`python -m pytest -q` → **109 passed**, up from 101.

| Suite | What it proves |
| --- | --- |
| `tests/test_safety.py` (16) | Uses the real `semtwin.Client` with an intercepting transport. Scored start, feedback, register, restart, unknown routes, foreign sessions, submit, give-up, auto procedures, non-allowlisted controls and over-long waits are never transmitted. Also covers quota, the guarded factory, the reserve, and no resend after an ambiguous write. |
| `tests/test_workflow.py` (9) | Band analyzer vs truth, ambiguous definitions, blurred frames, focus metric, spec parsing, advisor ledger and fallback, and an end-to-end run. |
| `tests/test_optimization.py` (13) | Accounting modes, bounded searches, monotonic sharpness, twin-rim merge, selection ranking, stage convention, all 16 official specs, and the worst-case bound below the usable budget. |
| `tests/test_live_regressions.py` (8) | **Live failure modes:** tied combs plus a higher-scoring spring, with and without the stub advisor (the live numbers). Excluded candidates are never reselected. Single-population springs are rejected for comb tasks (width + gap = pitch). The interdigitated comb gives same-type pitch and the narrower gap. A junction band cannot set the narrowest feature. Merged survey pairs request zooming. The official MEMS specs require two finger types. |

## 2. Offline autonomous benchmark (16 seeds, official MEMS specs)

Command: `python -m src.benchmark --seeds 1 2 4 6 7 9 10 12 3 5 8 11 13 14 15 16`.
Output: `outputs/benchmark/benchmark_20261217T141227_898802Z/`.

Each task runs separately with its own selector and tolerance, the stub advisor and conservative
accounting. Seeds 1, 2, 4, 6, 7, 9, 10 and 12 were used during development. Seeds 3, 5, 8, 11 and 13–16 were held out.

| Task (tolerance) | Accepted | Dev / held-out | Max abs. error (accepted) | Mean | Accepted outside tolerance |
| --- | --- | --- | --- | --- | --- |
| um-mems-pitch (1 %) | **15/16** | 8/8 · 7/8 | **0.016 %** | 0.006 % | 0 |
| um-mems-gap (3 %) | **15/16** | 8/8 · 7/8 | 0.35 % | 0.16 % | 0 |
| um-mems-width (2 %) | **6/6** single-width seeds (6/16 overall) | 3/8 · 3/8 | 0.14 % | 0.09 % | 0 |

Remaining rejections:
- **Width, 10 seeds.** The synthetic moving and fixed fingers differ in width (by 3–20 %). "Width of one electrode finger" is then ambiguous, and `auto` rejects instead of guessing.
- **Seed 13, gap and pitch.** The comb was outside the initial field, so the survey showed only the spring. The structure check rejected the spring measurement (k = 1). Its candidates were 63 % and 1246 % off, so without the check these would have been false accepts.

| Budget (conservative) | Value |
| --- | --- |
| Runs completed | 48/48 |
| Actions per run | 42–91 (median about 52) |
| Soft cap / usable budget | 120 / 153 |
| Max wall time (local rendering) | 38 s |

**Reading these results.**
- The synthetic SEM is this project's own model. Its rim makes max gradient agree with the truth partly by construction, so these errors do **not** validate the edge definition on the live instrument (§00).
- Pitch is the quantity least affected by that limitation.

## 3. Real sandbox frame (saved, 2026-12-15)

`python main.py --mode measure --image data/raw/sandbox_20261215T170538_213141Z.png --quantity width`

- The horizontal grating is selected correctly and all bands are located.
- **Rejected** with six explicit reasons: edges too broad, no repeat unit, edge-definition sensitivity 25 %, along-band variation, band-to-band variation, and U > tol.
- Root cause, from the readouts: focus 11.2 mm against stage WD 10.0 mm (DoF ≈ 98 µm), 300× survey magnification (pixel 413 nm), and heavy streak noise. The pipeline refuses to force a number, as required.
- Earlier numerical estimates from this frame are diagnostic only and are not used anywhere.

## 4. Live sandbox

- **Old workflow.** One run, aborted on budget (section 0). No live measurement has been made.
- **Optimised workflow, three runs with official specs.** All completed in 49 actions and all were rejected, because they measured the spring (§00). Fixed offline; not yet re-run live.
- **Next command** (run in the authenticated terminal):
  `python main.py --mode sandbox-run --challenge-json official_challenges.json --task-id um-mems-width`.
  It uses the official MEMS width spec (soimems, 2 %, 600 s, 180 actions) in a sandbox session only.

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
| Method agreement | `method_agreement_rel`: max deviation, from max gradient, of the estimators of the *same* edge definition (`gate_methods`). Alternative definitions (2-D contour and plateau crossing on rim profiles) are reported in `alternative_definition_offsets_rel` and excluded from the internal U. |
| Uncertainty | internal k=2 combination of precision, edge definition, between-frame and an assumed 0.1 px floor. **Excludes instrument scale calibration.** |

Acceptance thresholds (2 % tolerance → precision ≤ 1 %, method agreement ≤ 2 %, internal
U(k=2) ≤ 2 %, ≥ 8 px per feature, edge 10–90 ≤ 0.35 × feature) are engineering choices, not
certified limits. The "confidence" field from the advisor is a qualitative label, not a probability.
