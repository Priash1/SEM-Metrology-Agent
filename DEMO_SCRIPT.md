# Two-minute demonstration script

**Team Felmi**
- Priash Chondro Bormon — FH JOANNEUM
- Niko Koch — Graz University of Technology

This script uses only saved results from the live unscored sandbox runs of 17 December 2026 (seed 101). No new run is made during recording. The narration is about 240 words, which fits 2:00 at a calm pace.

## Before recording (off camera)

Open these folders. Paths are relative to the repository. `outputs/` is git-ignored and exists only on the machine that made the runs.

| Label | Folder |
| --- | --- |
| P | `outputs/runs/sandbox_run_20261217T165235_662937Z/` (pitch, accepted) |
| W | `outputs/runs/sandbox_run_20261217T173710_912506Z/` (width, accepted) |
| G | `outputs/runs/sandbox_run_20261217T181005_904383Z/` (gap, rejected) |

Prepare two terminal commands (PowerShell, offline, no network):

```powershell
# T1: safety and beam-energy guard tests (fast; slow end-to-end tests excluded)
.\.venv\Scripts\python.exe -m pytest -q tests/test_safety.py tests/test_beam_energy.py -m "not slow"

# T2: one-line summary of the three live runs (reads the saved result.json files)
.\.venv\Scripts\python.exe -c "import json;[print(r[:31],(m:=json.load(open(f'outputs/runs/{r}/result.json'))['measurement'])['quantity'],m['status'],m.get('value_m') or m.get('candidate_value_m'),round(100*m['uncertainty']['expanded_k2_rel'],2),'%') for r in ['sandbox_run_20261217T165235_662937Z','sandbox_run_20261217T173710_912506Z','sandbox_run_20261217T181005_904383Z']]"
```

Expected T2 output:

```
sandbox_run_20261217T165235_662 unit_period accepted 1.696571363862229e-05 0.23 %
sandbox_run_20261217T173710_912 width accepted 3.976260386838529e-06 1.17 %
sandbox_run_20261217T181005_904 gap rejected 8.727893009002449e-07 4.77 %
```

## Script

| Time | Visual | Narration |
| --- | --- | --- |
| 0:00–0:10 | Title card: "Universal SEM Metrology Agent · Challenge 3.3 · Team Felmi: Priash Chondro Bormon (FH JOANNEUM), Niko Koch (Graz University of Technology)" | "This is an autonomous SEM metrology agent. It drives the digital twin itself, and it refuses to report a number when the evidence is not good enough." |
| 0:10–0:25 | `src/microscope/guard.py` (allowlist), then terminal **T1** passing | "Safety is enforced in the HTTP transport. Scored runs, submissions, automatic procedures and foreign sessions are refused before anything is sent. Beam energy is allowed only for one sandbox task, between 3 and 15 kV." |
| 0:25–0:40 | P `frames/01_survey_initial.png`, then P `03_survey_candidates.png` (green box on the right comb) | "From a 300× survey, the agent ranks periodic structures and selects an interdigitated comb, not the folded spring above it." |
| 0:40–0:52 | W `focus_history.png` | "Focus and both stigmator axes are optimised manually, with bounded searches and no autofocus." |
| 0:52–1:10 | P `11_measurement_overlay.png` (L/R labels), then W `11_measurement_overlay.png` | "Moving and fixed fingers are told apart by what they are attached to. Only the finger overlap is measured. For the width, a 2-degree scan rotation removes pixel-locked edges." |
| 1:10–1:25 | Terminal **T2** output | "Live sandbox results: pitch 16.966 micrometres with 0.23 percent internal uncertainty, and width 3.976 micrometres with 1.17 percent. Both passed every internal check." |
| 1:25–1:45 | G `12_profiles.png` (zoom on the flat-topped rim peaks and the narrow gaps) | "The narrow gap was rejected. Edge definitions disagree by about 15 nanometres per edge, which is 3.7 percent of a 0.84 micrometre gap. Lowering the beam to 5 kV cut the blur by 23 percent; by our estimate, not enough. Note the flat rim peaks: four percent of pixels are clipped." |
| 1:45–2:00 | `FINAL_PROJECT_SUMMARY.md`, Limitations section | "Our limits: the scale is not validated against a reference, saturation is not yet a validation gate, and only 3 of the 16 tasks were run live. The agent says what it knows, and what it does not." |

## Assets used in the video

- **Saved SEM frames.**
  - P `frames/01_survey_initial.png` and `frames/02_survey_focused.png`.
  - P/W `frames/10_final_a0_f0.png` (raw final frames, if a clean image is wanted).
- **Overlays.**
  - P `03_survey_candidates.png`.
  - P `11_measurement_overlay.png` (pitch, 637×).
  - W `11_measurement_overlay.png` (width, 1449×, titled "3.9763 µm [accepted]").
  - G `11_measurement_overlay.png` (gap, rejected).
- **Plots.**
  - W `focus_history.png`.
  - G `12_profiles.png` (clipped rims at 65535).
  - P `12_profiles.png`.
- **Terminal.**
  - T1 (guard tests).
  - T2 (summary of the three runs).
  - Optionally the full suite, `python -m pytest -q`: 147 passed in about 3 minutes. Record it ahead of time and speed it up.
- **Documents.** README "Status" table, and `FINAL_PROJECT_SUMMARY.md` Limitations.

## Do not say or show

- That all 16 tasks are solved, that accuracy has been validated, or that the gap was measured within tolerance.
- The contents of `official_challenges.json`, credentials, or environment variables.
- The internal uncertainty presented as an accuracy figure.
