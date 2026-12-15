# Universal SEM Metrology Agent

Phase 1 of Challenge 3.3 for Microscopy Hackathon 3 in Graz. The offline agent takes a synthetic scanning electron microscope (SEM) image, locates a specified structure, measures it and saves the evidence. The optional official client supports challenge discovery and a single unscored sandbox acquisition.

**Start offline.** The default command needs no server account. The application has no registration, scored-run or answer-submission commands. It never uses automatic microscope procedures.

## Quick start

Run commands from the project root. With the existing Windows environment, use the interpreter directly if PowerShell activation is restricted.

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m pytest -q
```

For a fresh installation, create the environment once. For later sessions, run just the activation line for your shell.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For Windows Command Prompt, activate with `.venv\Scripts\activate.bat`.

**Linux and macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use `deactivate` to leave the environment. VS Code's Run and Debug panel has an offline measurement configuration with a task picker and a separate pytest configuration. Both use the project environment and require the Python Debugger extension.

## Take a measurement

```bash
python main.py
python main.py --mode mock --task width
python main.py --mode mock --task diameter
python main.py --mode mock --task distance
python main.py --task diameter --seed 7 --blur 2 --noise 10
```

The first command defaults to width. The default mock specimen uses seed 42, optical blur σ = 1.2 px, Gaussian read noise σ = 6 grayscale levels and a pitch of 5 nm/px. A different seed changes the geometry and noise realization. Use zero blur or noise to disable that effect. These options apply only to mock mode.

| Short name | Full command accepted by `--task` | Offline target |
| --- | --- | --- |
| `width` | `measure_electrode_width` | Widest complete rectangular electrode, measured across its short side |
| `diameter` | `measure_pillar_diameter` | Area-equivalent diameter of the largest complete circular pillar |
| `distance` | `measure_object_distance` | Straight-line distance between the centres of the two largest complete pillars |

These are local conventions. Use the live discovery commands below to read the actual competition tasks and their definitions.

### Read the results

The terminal prints a JSON record. Its `run_id` pairs the files from the same measurement. The timestamp is in UTC. The program writes each run under the project root.

| Location | Contents |
| --- | --- |
| `data/synthetic/` | Original mock PNG and a matching JSON file with calibration |
| `data/processed/` | Denoised, enhanced 8-bit view at the original resolution |
| `data/raw/` | Native sandbox PNG and its matching readouts as JSON |
| `outputs/images/` | Four panels showing the original, preprocessing, segmentation and measurement. Teal marks boundaries and yellow marks the measured segment. |
| `outputs/measurements/` | One JSON record and one CSV row per demo, plus a CSV per benchmark |
| `outputs/logs/agent.log` | Rotating log of mode, outcome and mock run ID, without remote responses or credentials |

For example, the default width run returned these fields.

```json
{
  "task": "measure_electrode_width",
  "measurement_pixels": 54.0,
  "pixel_size_m": 5e-9,
  "measurement_m": 2.7e-7,
  "measurement_nm": 270.0,
  "measurement_um": 0.27,
  "status": "success",
  "mode": "mock",
  "error": null
}
```

An undetected target produces `status: "failure"`, an explanation, null measurement fields in JSON, empty values in CSV, a diagnostic figure and exit code 1. Configuration or acquisition failures return a JSON error on stderr. No confidence values are inferred.

## How it works

1. **Acquire.** `MockSEM` draws rectangular electrodes, circular pillars and fine parallel lines with bright rims on a shaded background. SciPy applies optical blur before NumPy adds noise. A `Frame` owns a read-only copy of the pixels and a snapshot of the readouts. Only the simulator and independent evaluator use drawing coordinates.
2. **Inspect image quality.** The variance of the Laplacian measures high-frequency detail on the original image, scaled to 8-bit intensity units. Compare like scenes at similar noise levels. Noise can increase the score. Phase 1 reports it without changing microscope focus.
3. **Preprocess.** Apply a 3 × 3 median filter and Gaussian smoothing, stretch the range to 8 bits, then apply contrast-limited adaptive histogram equalization (CLAHE). The pixel grid and calibration stay fixed.
4. **Detect.** Otsu thresholding separates bright structures from background. Morphological opening and closing remove small specks and fill small gaps. OpenCV contours, component areas and centroids describe each region. Circularity and enclosing-disk fill identify pillars. Rotated rectangular bounds distinguish electrodes and thin lines. Canny edges provide an independent diagnostic in the notebook.
5. **Measure and validate.** For width, project each electrode's boundary onto its short axis. Use the median on each side across the central 60% of the length and account for pixel-centre sampling. For diameter, use `2 * sqrt(area_pixels / pi)`. For spacing, use the Euclidean distance between centroids. Reject absent targets and non-finite, non-positive or implausibly long segments.
6. **Calibrate.** Compute `physical_size_m = size_in_pixels * pixel_size_m` before rounding. For example, 48 px at 5 nm/px gives 2.4 × 10⁻⁷ m, or 240 nm. Live calibration always comes from the same acquired frame's `readouts["pixel"]`. Missing or invalid pitch fails explicitly. Conversion to µm and nm is for reporting and display.

## Verify the baseline

```bash
python -m pytest -q
python -m src.evaluation
```

The tests use independent shapes, blank and invalid arrays, multiple mock specimens, 16-bit frames, fake client responses and artifact round trips. They require no credentials. The benchmark uses seeds 0 through 49 at the default imaging settings. It calculates ideal sizes from the drawing primitives separately from the image analysis. Each row records `abs(measured - reference)` in pixels and metres and `100 * absolute_error_pixels / reference_pixels` as a percentage. Failed measurements remain in the file with missing errors.

The Phase 1 benchmark produced these results on the synthetic specimens.

| Measurement | Successful | Mean absolute error (px) | Maximum absolute error (px) | Maximum relative error |
| --- | ---: | ---: | ---: | ---: |
| Width | 50/50 | 0.0000 | 0.0000 | 0.0000% |
| Diameter | 50/50 | 0.5948 | 0.7631 | 0.7481% |
| Centre distance | 50/50 | 0.0240 | 0.0857 | 0.0468% |

The synthetic electrodes are axis-aligned and well separated. Zero width error here does not establish accuracy on real SEM images. The diameter estimate includes the effect of image sampling and the simulated bright rim.

For interactive exploration, open `notebooks/01_exploration.ipynb` in VS Code with the Jupyter extension and select the project `.venv` kernel. A fresh environment needs `python -m pip install ipykernel` for notebook use. Run the cells in order to inspect the segmentation, compare blur and noise, and compute error tables.

## Optional official sandbox

Read the [player guide](https://virtual-sem-hackathon.bracara-photonics.com/guide?competition=universal-sem-metrology), [API reference](https://virtual-sem-hackathon.bracara-photonics.com/docs), [client README](https://github.com/daguiam/semtwin-hackathon), [agent instructions](https://github.com/daguiam/semtwin-hackathon/blob/main/AGENTS.md) and [examples](https://github.com/daguiam/semtwin-hackathon/tree/main/examples). The [public leaderboard](https://virtual-sem-hackathon.bracara-photonics.com/leaderboard?competition=universal-sem-metrology) is separate from this project.

With Git on your PATH, install the optional client from the official repository.

```bash
python -m pip install -r requirements-live.txt
```

Use an existing operator key for the intended competition. Set it in the current terminal through a hidden prompt. Keep it out of notebooks, files, shell history, screenshots and VS Code configurations.

**Windows PowerShell**

```powershell
$env:SEMTWIN_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
$secret = Read-Host "Existing SEMTWIN_KEY" -AsSecureString
$env:SEMTWIN_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
Remove-Variable secret
```

**Linux and macOS in Bash or Zsh**

```bash
export SEMTWIN_URL=https://virtual-sem-hackathon.bracara-photonics.com
export SEMTWIN_KEY="$(python -c 'from getpass import getpass; print(getpass("Existing SEMTWIN_KEY: "))')"
```

Run these commands in the same terminal. Replace `ID_FROM_LIST` with an ID returned by the first command.

```bash
python main.py --mode list-challenges
python main.py --mode list-challenges --challenge-id ID_FROM_LIST
python main.py --mode sandbox
```

The first two operations call `Client.challenges()` and `Client.challenge(id)` on the track associated with your key. Sandbox mode opens a new unscored `Client.session()`, calls `acquire()` once, closes that session in a `finally` block and releases the client. It saves the native frame and readouts, then reports its calibration and focus metric. It does not interpret mock commands as real tasks.

If your sandbox limit is reached, the wrapper leaves existing sessions untouched. Check the viewer for a session you own or wait for expiry. For rate-limited or busy responses, the wrapper respects the requested delay and retries a refused request at most twice. It stops retrying delays over one minute and honours any remaining cooldown before cleanup. Avoid repeated calls in a loop. Remove the key when finished with `Remove-Item Env:SEMTWIN_KEY` in PowerShell or `unset SEMTWIN_KEY` in Bash or Zsh.

## Project map

```text
SEM-Metrology-Agent/
├── main.py
├── README.md
├── requirements.txt
├── requirements-live.txt
├── pytest.ini
├── .gitignore
├── .venv/                         local Python 3.11 environment
├── .vscode/
│   └── launch.json
├── config/
│   ├── __init__.py
│   └── settings.py
├── src/
│   ├── __init__.py
│   ├── evaluation.py
│   ├── microscope/
│   │   ├── __init__.py
│   │   ├── sem_client.py
│   │   ├── mock_sem.py
│   │   └── image_acquisition.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── denoising.py
│   │   ├── contrast.py
│   │   └── focus.py
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── segmentation.py
│   │   ├── edge_detection.py
│   │   └── object_detection.py
│   ├── measurement/
│   │   ├── __init__.py
│   │   ├── geometry.py
│   │   ├── width.py
│   │   ├── diameter.py
│   │   ├── distance.py
│   │   └── calibration.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── task_parser.py
│   │   ├── planner.py
│   │   └── controller.py
│   └── utils/
│       ├── __init__.py
│       ├── visualization.py
│       ├── storage.py
│       └── logger.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── outputs/
│   ├── images/
│   ├── measurements/
│   └── logs/
├── notebooks/
│   └── 01_exploration.ipynb
└── tests/
    ├── test_agent.py
    ├── test_calibration.py
    ├── test_detection.py
    ├── test_measurement.py
    ├── test_sem_client.py
    └── test_visualization.py
```

The data and output directories contain `.gitkeep` placeholders. Generated files, environment files and caches are ignored by Git.

| Module | Responsibility |
| --- | --- |
| `main.py` and `config/settings.py` | Parse CLI options, select a mode, define project paths and supply mock defaults. |
| `microscope/image_acquisition.py` | Define the calibrated `Frame` and the small `ImageSource` interface. |
| `microscope/mock_sem.py` and `sem_client.py` | Generate local images or wrap the official client. Live imports are optional. |
| `preprocessing/` | Provide independent smoothing, contrast and focus functions and compose them in `preprocess`. |
| `detection/` | Build masks, extract edges, classify contours and retain geometry in image coordinates. |
| `measurement/` | Represent a measured segment in `geometry.py`, compute its length with a task-specific algorithm and apply SI conversion in `calibration.py`. |
| `agent/` | Parse task names, select a rule in `planner.py` and coordinate acquisition, analysis and reporting in `controller.py`. |
| `utils/` | Render calibrated panels, persist data and write bounded application logs. |
| `evaluation.py` | Compare the agent to ideal synthetic geometry without feeding reference values to the detector. |

## Limitations and Phase 2

- **Real tasks.** Verify authenticated discovery, descriptions, acquisition and cleanup with an existing key. Read the actual target and answer definitions before designing new rules.
- **Optics.** Test manual focus and astigmatism sweeps in the sandbox. Model drift, saturation, charging and scan noise, and study how the focus metric responds.
- **Detection.** The baseline expects separated bright shapes against a dark background. It discards clipped or very small components and uses simple aspect-ratio and circularity limits. Add tests for clutter, holes, low contrast, touching objects and ambiguous target selection.
- **Metrology.** The current conversion assumes an isotropic pixel pitch and untilted image plane. Compare subpixel edge fits and circle fitting with independent references, estimate repeatability and report uncertainty only after validation.
