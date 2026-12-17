# Task coverage matrix

Statuses are assigned only where there is evidence: Not investigated · Specification understood ·
Implemented · Synthetic tested · Sandbox attempted · Sandbox demonstrated · Reference validated · Blocked.

## Official tasks (all 16, from `official_challenges.json`, read-only listing)

Every official task shares these settings:
- Budget: 600 s ("wall" timing), 180 actions, 1 attempt, no restart.
- Brief: "starts far from the stage centre with severe column misalignment, defocus, tilt and scan
  rotation; the target may be outside the initial field; automatic corrections are disabled".

The parser (`src/agent/spec.py`) removes this shared boilerplate and reads the task-specific
sentences. It takes the tolerance from "The relative error must be at most X%".

`Parsed as` is the output of `spec_from_challenge`. It is covered by
`tests/test_optimization.py::test_official_mems_specs_parse_with_correct_definitions`.

| Task id | Specimen | Measurand (official wording, short) | Tol. | Parsed as | Status | Evidence / gap |
| --- | --- | --- | --- | --- | --- | --- |
| um-mems-width | soimems | width of one electrode finger on the comb | 2 % | periodic_bands / width / auto, k = 2 (comb connectivity) | **Synthetic tested · Sandbox accepted (live, seed 101: 3.9763 µm, U 1.17 %)** | Run `…T173710_912506Z`, 1449× with a 2° scan dither (lock 0.05). Threshold/gradient/area agree within 0.9 %; the plateau offset of +8.7 % is reported, not in U. Caveats: 4.3 % clipped rims (`saturation_ok` = false, not gated); the scale is not validated (VALIDATION_REPORT §000000). |
| um-mems-pitch | soimems | centre-to-centre of adjacent **moving** fingers, skip the fixed one | 1 % | periodic_bands / unit_period, k = 2 (comb connectivity) | **Synthetic tested · Sandbox accepted (live, seed 101: 16.9657 µm, U 0.23 %)** | Live run `…T165235_662937Z` at 637×. Across magnifications (397/545/637×), 17.008/16.980/16.966 µm: a 0.25 % scale-type spread, not in U. Moving fingers are identified by attachment to the perforated shuttle. |
| um-mems-gap | soimems | the **narrower** of the two gaps beside a moving finger | 3 % | periodic_bands / gap / min, k = 2 (comb connectivity) | **Synthetic tested · Sandbox attempted (rejected, definition-limited)** | Latest run `…T181005_904383Z`: candidate 0.8728 µm, internal U 4.77 %, definition agreement 3.74 %. Max-gradient vs threshold/area edges differ by ≈ 15 nm per edge (constant in nm). A 5 kV test cut the edge blur by 23 % but was reverted by the saturation rule; no gap was measured at 5 kV; an estimate (not a measured result) puts U near 3.9 %, still above 3 %. Limitation documented (VALIDATION_REPORT §000000). |
| um-pic-grating-pitch | photonic | centre-to-centre pitch of adjacent teeth | 1 % | periodic_bands / adjacent_spacing | Specification understood | Same band recipe. No synthetic grating model, not run live. |
| um-lens-period | metalens | row spacing of square test lattice, principal axis | 1.5 % | periodic_bands / unit_period | Specification understood | Profiles average pillars along rows. 2-D lattice not modelled synthetically. |
| um-pic-spiral-pitch | photonic | centre-to-centre spacing of adjacent buried spiral turns under heater | 2 % | periodic_bands / adjacent_spacing | Specification understood | Buried, low-contrast target under metal. Contrast and polarity are untested. |
| um-asic-m1/m2/m3/m4-width | asic | width of the n-th band from the left (at zero stage/scan rotation) | 4/4/2.5/2 % | not executable | Specification understood · **Blocked** | Needs indexed band selection and scan-rotation compensation (not implemented). |
| um-asic-pad | asic | full side length of square bond pad incl. metal under passivation | 1.5 % | not executable | Specification understood | Needs an isolated-square analyzer. |
| um-lens-diameter | metalens | outside diameter of circular metalens | 1 % | circle (not executable) | Specification understood | Needs a circle/diameter analyzer in the universal workflow. |
| um-lens-pillar-diameter | metalens | top diameter of a single pillar | 3 % | circle (not executable) | Specification understood | Same circle analyzer gap. |
| um-pic-grating-duty | photonic | raised tooth width / pitch (dimensionless) | 3 % | not executable | Specification understood | Ratio output is not supported. Width and pitch exist separately. |
| um-tilt-height | soimems | true finger height using tilt projection | 3 % | not executable | Specification understood | Needs a tilt-series height analyzer. `tilt` is not on the control allowlist. |
| um-pic-cladding | photonic | oxide wall height / SiN block height (dimensionless) | 4 % | not executable | Specification understood | Cross-section height ratio is not implemented. |

### Gaps shared by every official task
- **Scan rotation and tilt at start.** The workflow measures at the detected band orientation, so
  it does not need zero rotation. Indexed ("n-th band from the left") tasks need rotation compensation.
- **Column misalignment.** Gun shift/tilt and aperture controls are not on the safety allowlist,
  so only focus and stigmation are corrected.
- **Target outside the initial field.** There is no search pattern yet: the workflow aborts if
  the focused survey shows no periodic structure. If the target is lost after a move, the agent
  zooms out once (3×), re-finds it and returns. If the measured repeat structure contradicts the
  task (e.g. k = 1 instead of an interdigitated k = 2), the agent returns to the survey and tries
  the next candidate once.
- **Official runs are not enabled.** The safety guard denies `start`, `submit`, `give_up`, `restart`
  and every non-allowlisted path. Nothing in this repository can consume an official attempt.

## Measurement families in the shared framework

| Family | Quantities | Status | Notes |
| --- | --- | --- | --- |
| Periodic bands (fingers, beams, lines, gratings) | width, gap (min/max), adjacent_spacing, unit_period, populations | Synthetic tested | Rim-aware edges (SE edge brightening). Same-definition gate. The plateau definition is reported as a systematic. |
| Isolated line / square pad | width, side | Not implemented in the universal workflow | Legacy Phase-1 mock only |
| Circle / pillar / lens | diameter | Not implemented in the universal workflow | Legacy Phase-1 mock only |
| Ratio tasks (duty, cladding) | dimensionless | Not implemented | Would combine two band quantities |
| Height from tilt | height | Not implemented | Needs `tilt` control and two views |

Adding a family means adding a detector and an analyzer that return the same `analysis` and
`decision` structures. Spec, workflow, safety, budget and evidence are shared.
