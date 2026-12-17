# Universal SEM Metrology Agent: Final Project Summary

Microscopy Hackathon 3, Challenge 3.3 · 17 December 2026

**Team Felmi**
- Priash Chondro Bormon — FH JOANNEUM
- Niko Koch — Graz University of Technology

## Goal

The goal was an agent that operates the SEM digital twin by itself. Starting from a misaligned, defocused instrument, it should locate a structure, image it well enough to measure, and return a dimension in SI units with a stated uncertainty. When the evidence is not good enough, it should refuse to answer rather than force a number.

## Approach

The agent follows one recipe for every task. A task specification (quantity, selector, tolerance, budget) is parsed from the official challenge text, then the agent runs:

1. survey and rank periodic candidate structures;
2. centre the target and zoom adaptively;
3. focus and correct astigmatism manually (no automatic procedures);
4. take fresh frames;
5. measure with several independent subpixel methods;
6. validate and decide.

Two rules hold throughout:

- **Deterministic core.** Pixel calibration, edge location, uncertainty and the accept/reject decision never depend on a language model. Claude is an optional, bounded advisor: it cannot change a number or override a rejection. The live runs reported here used the deterministic advisor.
- **Sandbox only, enforced in the transport.** An HTTP allowlist refuses scored-run start, submit, give-up, automatic procedures and sessions the process did not create, before any byte is sent. Beam energy (`hv`) is not on the default allowlist. Only the sandbox narrow-gap task opts in, limited to 3–15 kV. A budget guard keeps a reserve of the action budget (180 actions, 15 % reserve).

## What was built for MEMS comb metrology

- **Comb identification by connectivity** (`src/measurement/comb.py`). Rim-dominated SE contrast made intensity segmentation merge each moving/fixed finger pair. The agent now:
  - finds the finger overlap from the fingers' own extents;
  - labels each finger by the side it is attached to;
  - identifies the moving comb by its attachment to the perforated shuttle;
  - measures only inside the overlap.
- **Pitch.** A Theil–Sen fit of same-type finger centres, cross-checked against autocorrelation, Fourier analysis, and moving vs fixed populations.
- **Edge definition on SE rims.**
  - Four definitions (threshold, max-gradient, erf, area-coverage) must agree within tolerance.
  - A physical-consistency test discards any definition that places edges where the data show pure trench. The 50 %-of-plateau definition fails this test on undithered live frames.
- **Edge quantisation.** Live frames were found to be grid-locked: every edge in a frame shares one sub-pixel phase. A verified, reversible 2° scan-rotation dither removes the lock, and a measured quantisation term enters the uncertainty.
- **Acquisition.** The zoom keeps the comb overlap in the field. A schema-verified beam-energy step exists for the narrow gap. Reacquisition stops when more frames at the same conditions cannot change the verdict.

## Results (live unscored sandbox, soimems specimen, seed 101)

| Task | Outcome | Value | Internal U (k=2) | Actions (of 180) |
| --- | --- | --- | --- | --- |
| Electrode pitch (moving fingers) | internally accepted | 16.9657 µm | 0.23 % | 45 |
| Electrode width | internally accepted | 3.9763 µm | 1.17 % | 55 |
| Narrow electrode gap | **rejected** | candidate 0.8728 µm | 4.77 % (tolerance 3 %) | 77 |

- **Pitch** (637×): three frames agree to 0.008 %. Autocorrelation, Fourier and moving-vs-fixed estimates agree within 0.13 %.
- **Width** (1449×, dithered): three frames agree within 0.02 %. Three edge definitions agree within 0.9 %.
- **Offline:** 147 automated tests pass, including the transport-level safety tests.

## Why the gap was rejected

At 1449× the narrow gap spans 10 px, so sampling is adequate. However, the max-gradient edges sit about 15 nm further inside the material than the threshold and area edges.

- That offset is 0.75 % of the width but 3.6 % of a 0.84 µm gap.
- It is constant in nanometres and grows with the SE edge blur, so neither higher magnification nor more frames removes it. Three reacquisitions gave 3.74, 4.04 and 3.61 %.
- **Beam-energy test.** Lowering the beam energy to 5 kV reduced the edge blur by 23 % without charging. The change was reverted by an absolute saturation rule that was poorly designed, because the 15 kV baseline is itself more saturated. No gap was measured at 5 kV. Our estimate, which assumes the definition offset scales with the measured blur, is that the uncertainty would have been about 3.9 %, still above the 3 % tolerance. This is a projection, not a result.

The rejection is therefore correct, and no validation threshold was relaxed.

## Limitations

- **No accuracy validation.** The pixel scale was not checked against an independent reference, and the internal uncertainty is not a statement of accuracy. The pitch drifts by 0.25 % between 397× and 637×, which looks like a magnification-dependent scale; this is not in the uncertainty.
- **Saturation and clipping.** In the 1449× frames, 4.2–4.3 % of pixels have bright rims clipped at the 16-bit limit. Saturation is reported (`saturation_ok` = false) but is not a validation gate, so the accepted width was measured on clipped rims. Offline tests show that clipping shifts the measured gap and can make edge definitions agree artificially. It is an uncontrolled bias.
- **Edge-definition systematic.** The plateau-referenced definition differs from the consistent definitions by +8.7 % on the width. It is reported separately (`definition_limited`), not folded into the uncertainty.
- **Single specimen geometry.** All live results come from one sandbox seed. Repeatability across seeds and on real instruments is untested.
- **Task coverage.** Only 3 of the 16 official tasks were run live: two were accepted and one was rejected.
  - Three more parse to executable specifications but have not been run live: grating pitch, lens lattice period and spiral pitch.
  - Ten need analyzers that do not exist yet: indexed ASIC tracks, square pad, circle diameters, duty-cycle ratio, tilt height and cladding ratio.
  - The project does **not** solve all 16 tasks.

## Next steps

1. Run the three executable but untested tasks in the sandbox, starting with grating pitch.
2. Add saturation as a validation gate, use a relative saturation rule in the beam step, and lower the contrast to avoid clipping.
3. Validate the scale against a reference pitch, and repeat the MEMS results on further sandbox seeds.
4. Implement the missing analyzers (circle, square, indexed band, ratio, tilt height).
