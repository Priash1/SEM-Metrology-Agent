# Two-minute demonstration script

No video has been recorded yet. This is the script and shot list for recording one.

**Prepare** (before recording, not on camera):
`python main.py --mode demo --sim-seed 8 --quantity width` (about 1 minute). Open the newest
`outputs/runs/demo_*` folder. For a live take, set `SEMTWIN_URL`/`SEMTWIN_KEY` and use
`--mode sandbox-run --challenge-json official_challenges.json --task-id um-mems-width` instead, recording only if the run completes.

| Time | Shot | Narration |
| --- | --- | --- |
| 0:00–0:12 | Title, then README header | "An autonomous SEM metrology agent. Deterministic measurement, Claude as a bounded advisor, sandbox-only by construction." |
| 0:12–0:30 | `src/microscope/guard.py` allowlist, then `pytest tests/test_safety.py -q` passing | "Every HTTP request passes an allowlist. Submit, start, give-up and foreign sessions are refused before anything is sent, and the tests prove it." |
| 0:30–0:45 | Terminal running the demo command; JSON result | "One command: survey, find the electrodes, centre, zoom, focus, correct astigmatism, measure." |
| 0:45–1:00 | `frames/01_survey_initial.png` → `02_survey_focused.png` + `03_survey_candidates.png` | "It starts defocused. A depth-of-field-scaled sweep finds focus, then periodic structures are ranked." |
| 1:00–1:15 | `focus_history.png` | "Coarse and fine focus and both stigmator axes, all manual controls, with no autofocus." |
| 1:15–1:35 | `11_measurement_overlay.png`, `12_profiles.png` | "Edges from three independent subpixel methods plus a 2-D contour check. The repeat unit, two gap populations and two electrode populations are detected, not assumed." |
| 1:35–1:50 | `result.json`: value, uncertainty components, checks | "SI result with precision, method agreement and internal uncertainty kept separate. Calibration is not claimed as validated." |
| 1:50–2:00 | Saved real sandbox frame rejection (`--mode measure`) | "On a defocused real frame it refuses to answer and says why, instead of forcing a number." |
