# ParticleFlow

Measure visible particles in AVI, MP4 and WMV videos using particle tracking
velocimetry (PTV). Detect particles, link observations into tracks, select movements
by appearance and speed, then export maps, a tracking replay and numeric results.
Compare saved layers of one recording without processing its videos again.

## Contents

- [Setup and first analysis](#setup-and-first-analysis)
- [Commands](#commands)
- [Compare layers 1-5](#compare-layers-1-5)
- [Parameter reference](#parameter-reference)
- [Read the results](#read-the-results)
- [Troubleshooting](#troubleshooting)
- [Demo and tests](#demo-and-tests)

## Setup and first analysis

### 1. Set up Python

Use Python 3.11 or newer. Open PowerShell in the project root (the folder containing
`main.py`) and run:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
~~~

For later sessions, activate the existing environment with the second command.
Run all commands below from the project root. Video and output paths are relative
to the current working directory.

### 2. Choose a video

Edit [configs/default.toml](configs/default.toml). Set `video.path` to your video,
then check the detection aperture, tracking range and calibration. This file is a
working configuration for a TACSI clip; its values need tuning for other footage.

### 3. Inspect detections

~~~powershell
python main.py preview --config configs/default.toml
python main.py preview --config configs/default.toml --frame 50
~~~

Open `results/<video stem>/preview/detection_preview.png`. Check several frames:
the marked centers should follow real particle images, including dim particles.
The preview also saves `detections.csv` and `detection_summary.json` with size and
brightness distributions to help choose thresholds. It does not evaluate motion.

### 4. Try a short analysis

~~~powershell
python main.py analyze --config configs/default.toml --stop-frame 50 --output "results/tuning"
~~~

This processes source frames before frame 50, starting at `video.start_frame`.
Use a range containing at least two readable processed frames. Inspect the maps,
`particles.csv` and `velocity_segments.csv`; tune the parameters below if needed.

### 5. Analyze through the end and save a replay

~~~powershell
python main.py analyze --config configs/default.toml --stop-frame 0 --replay
~~~

Results go to `results/<video stem>/`. The console prints the input, output,
selected particle count and status. Open `tracking.avi` to inspect particle IDs
and selected movements, then use `summary.json` for the overall statistics.

## Commands

### Analyze one video

Override the input and destination without editing the configuration:

~~~powershell
python main.py analyze --config configs/default.toml --video "data/raw/example.mp4" --output "results/example"
~~~

`track` runs the same analysis and always saves the replay:

~~~powershell
python main.py track --config configs/default.toml
~~~

The optional `--flow` flag on `track` is retained for compatibility; flow plots
are already included.

| Option for `analyze` / `track` | Meaning |
| --- | --- |
| `--config PATH` | Configuration file; defaults to `configs/default.toml`. |
| `--video PATH [PATH ...]` | One or more videos or quoted wildcard patterns; otherwise use `video.path`. |
| `--output DIR` | Destination; defaults to `results/<video stem>`. Multiple videos receive subfolders. |
| `--step N` | Override `video.step`; analyze every Nth source frame. |
| `--stop-frame N` | Override the exclusive stop frame; `0` means the end. |
| `--replay` | Save `tracking.avi`; automatic for `track`. |
| `--trail-length N` | Replay trail history in processed frames; default `20`, minimum `1`. |

For `preview`, `--config` chooses the configuration, `--video` overrides its
video, `--frame` chooses one source frame (default: `video.start_frame`), and
`--output` overrides `results/<video stem>/preview/`.

### Analyze several videos or layers

~~~powershell
python main.py analyze --config configs/default.toml --video "data/raw/TACSI 1/*.avi" --output "results/new_run/TACSI_1"
~~~

Each video receives a folder named after its filename stem, such as
`results/new_run/TACSI_1/TACSI_1_layer_1/`. Duplicate stems receive suffixes.
Batch processing continues after individual failures and reports a nonzero exit
code if any video fails.

All videos in one command use the same settings. Use separate configurations
when detection, linking or calibration must differ. For layer comparisons, use
consistent selection settings and comparable recording intervals.

### Change selection or grid settings without retracking

Reuse a completed PTV analysis:

~~~powershell
python main.py flow --tracking-dir "results/example" --output "results/example_reused"
~~~

Apply the `[selection]` and `[grid]` sections from another configuration:

~~~powershell
python main.py flow --tracking-dir "results/example" --config configs/default.toml --output "results/example_refiltered"
~~~

Without `--config`, the saved settings are reused. With it, only selection and
grid settings change. Saved calibration, detections and linking remain in use.
The command reads `summary.json`, `trajectories.csv` and
`frame_diagnostics.csv`; it does not need the original video.
The default output, if omitted, is `results/reused-flow`.

Changes to preprocessing, detection, tracking, exclusion, source frame range or
calibration require a new `analyze` run. Older PIV/tracking outputs must also be
reanalyzed to produce the current PTV files (`schema_version = 2`).

## Compare layers 1-5

The comparison script lives at
[src/particleflow/compare_layers.py](src/particleflow/compare_layers.py).
After the editable installation above, run it as a module from the project root:

~~~powershell
python -m particleflow.compare_layers --results-dir "results/TACSI_201126/TACSI_1"
~~~

Point `--results-dir` to the parent containing all five layer result folders:

~~~text
results/TACSI_201126/TACSI_1/
    TACSI_1_layer_1/
    TACSI_1_layer_2/
    TACSI_1_layer_3/
    TACSI_1_layer_4/
    TACSI_1_layer_5/
~~~

Each folder must contain `summary.json` and `velocity_field.npz` from the current
PTV pipeline. Names must end in `layer_1` through `layer_5`; exactly one folder
per layer is required. The script checks matching position/speed units and field
dimensions.

The command saves two images in that parent folder:

| File | What it shows |
| --- | --- |
| `layer_speed_comparison.png` | Five speed maps, layer 5 at the top and layer 1 at the bottom, sharing one color scale. Empty cells show speed 0; gray means nonempty cells below `min_samples`. |
| `layer_speed_comparison_bar.png` | One horizontal bar chart: layer on the y-axis, overall mean particle speed on the x-axis, with layer 1 at the bottom. |

The bar values come from each layer's saved `summary.json.mean_speed`: selected
movement speeds weighted by their elapsed time. They are not an equal average of
grid cells or an equal average of particles. Missing means are labeled
"No selected movement".

For other saved recordings:

~~~powershell
python -m particleflow.compare_layers --results-dir "results/TACSI_201126/TACSI_2"
python -m particleflow.compare_layers --results-dir "results/TACSI_201126/TACSI_3"
~~~

| Comparison option | Meaning |
| --- | --- |
| `--results-dir DIR` | Required parent folder containing layers 1-5. |
| `--title TEXT` | Title for both plots; defaults to the parent folder name. |
| `--output PATH` | Custom image path. Currently both figures use this same path, so the bar chart replaces the map image. Omit this option to retain both images. |

The comparison reads saved measurements; editing `default.toml` does not change
existing results. To compare a different selected population, first rerun `flow`
for each layer into a new set of folders. Use comparable selection, timing and
calibration across layers. Uncalibrated comparisons are in px/s and require
matching image scale to represent comparable physical speeds.

## Parameter reference

The current values below match [configs/default.toml](configs/default.toml).
They are starting settings, not universal detection thresholds. TOML comments
begin with `#`; change the value after `=` to change a setting. Numeric settings
must be finite; minimum/maximum bounds are inclusive unless noted.

### Video: input and timing

| Parameter | Current value | Meaning |
| --- | --- | --- |
| `path` | `"data/raw/TACSI 1/TACSI_1_layer_5.avi"` | Input AVI, MP4 or WMV path. |
| `start_frame` | `0` | First source frame to process, indexed from zero; integer >= 0. |
| `stop_frame` | `0` | Exclusive source stop index. `0` means end; otherwise it must exceed `start_frame`. |
| `step` | `1` | Process every Nth source frame, starting at `start_frame`; integer >= 1. Larger values reduce the observations available for linking. |
| `fps_override` | `0.0` | Source frames per second. `0` uses video metadata; a positive value replaces it. Use the original source FPS, even when skipping frames. |

Timing uses actual source frame differences divided by FPS, including gaps.
For variable-frame-rate recordings, convert to constant frame rate before making
quantitative speed comparisons. OpenCV must support the video's codec as well
as its container extension.

### Preprocessing: prepare images for detection

These settings affect detection images. Raw brightness is measured separately
before preprocessing. Trackpy also performs its own bandpass/background removal.

| Parameter | Current value | Meaning |
| --- | --- | --- |
| `median_size` | `3` | Median filter width in pixels to suppress isolated noise. `0` disables it; otherwise use an odd integer >= 3. Too large can remove small particles. |
| `gaussian_sigma` | `0.7` | Gaussian smoothing standard deviation in pixels; `0` disables it. Larger values blur nearby spots together. |
| `background_size` | `0` | Morphological opening kernel width for background subtraction. `0` disables it; otherwise use an odd integer >= 3, substantially larger than particle images. |
| `clahe_clip_limit` | `0.0` | Local contrast enhancement strength; `0` disables it. Positive values can reveal dim spots and amplify noise. |

### Detection: find particle candidates

| Parameter | Current value | Meaning |
| --- | --- | --- |
| `diameter` | `25` | Detection aperture width in pixels; odd integer >= 3 and smaller than each image dimension. Choose slightly larger than the largest spot of interest. Also sets the raw brightness aperture. |
| `min_mass` | `1000.0` | Minimum integrated spot brightness after preprocessing and Trackpy background removal; >= 0. Lower values retain dim spots and more noise. |
| `min_signal` | `0.0` | Minimum peak signal reported by Trackpy; >= 0. Raising it rejects weak peaks. This is separate from raw brightness selection. |
| `separation` | `0.0` | Minimum distance between candidate centers in pixels; `0` uses `diameter + 1`. Large values can suppress nearby particles. |

`diameter` is an aperture setting, not a measured physical particle diameter.
Processed `mass`/`signal` and raw `brightness` have different meanings and scales.

### Tracking: link detections across frames

| Parameter | Current value | Meaning |
| --- | --- | --- |
| `search_range` | `15.0` | Maximum linking displacement in original pixels between processed frames; must be > 0. Increase for faster motion; excessive values create ambiguous or incorrect links. |
| `memory` | `3` | Allowed consecutive missing processed frames before losing a particle ID; integer >= 0. Helps with shimmer. `0` allows no missing frames. |

These settings use processed frames, so changing `step` changes the time between
linking opportunities. The search radius is not automatically enlarged across a
gap. No missing positions are invented; a gap speed averages motion between the
observed endpoints. The replay does not draw trail connections across gaps.

### Selection: choose which measurements contribute

Size and brightness bounds apply to each track's **median** appearance. Length
and visibility checks apply to tracks; speed and direction can select individual
movement segments (the displacement between successive observations).

| Parameter | Current value | Meaning |
| --- | --- | --- |
| `min_track_length` | `5` | Minimum number of observed detections per track; integer >= 2. Missing frames do not count as detections. |
| `min_observed_fraction` | `0.5` | Detections divided by possible processed-frame observations between the track's first and last detection; greater than 0 and <= 1. Raising it requires more continuous visibility. |
| `min_size_px` | `0.0` | Minimum track median apparent radius of gyration in pixels; >= 0. |
| `max_size_px` | `0.0` | Maximum track median apparent radius of gyration; `0` disables the upper bound. Otherwise must be >= `min_size_px`. |
| `min_brightness` | `0.0` | Minimum track median raw grayscale aperture-mean intensity, on the 0-255 scale. |
| `max_brightness` | `255.0` | Maximum track median raw brightness; between `min_brightness` and 255. `0` is an actual brightness limit. |
| `min_speed` | `0.0` | Minimum accepted speed, in px/s without calibration or mm/s with calibration; >= 0. |
| `max_speed` | `0.0` | Maximum accepted speed; `0` disables the upper bound. Otherwise must be >= `min_speed`. |
| `speed_mode` | `"segment"` | `"segment"`: test each movement's speed. `"track_median"`: test median speed across the track's movements; individual speeds outside the range can remain. |
| `direction` | `"all"` | `"all"` accepts any direction. `"inward"` requires the movement endpoint to be closer to the geometric image center. |
| `edge_fraction` | `0.0` | Used only for inward selection. `0` allows inward movement anywhere; `0.2` requires the movement to start in an outer 20% edge band. Must be >= 0 and < 0.5. |

Apparent size describes the processed spot's intensity distribution, not a
geometric radius or physical particle diameter. Raw brightness is averaged inside
a circular aperture set by `detection.diameter`; exposure, background and aperture
changes affect its interpretation.

For example, replace these lines inside the existing `[selection]` section to
keep only inward segments starting near an edge:

~~~toml
direction = "inward"
edge_fraction = 0.2
~~~

This selects individual movement intervals. A particle that enters from an edge
is not automatically included for its entire later trajectory.

### Grid: average selected movements into maps

| Parameter | Current value | Meaning |
| --- | --- | --- |
| `cell_size_px` | `128` | Target cell width/height in original pixels; integer >= 1. Cells cover the full frame and may be slightly smaller to fit. Larger cells improve support but reduce spatial detail. |
| `min_samples` | `2` | Minimum selected movement segments supporting a cell; integer >= 1. Counts segments, not unique particles. |

Segments contribute at their spatial midpoints, weighted by elapsed time.
Cells with no selected movements store scalar speed 0 as an empty-cell convention.
Nonempty cells below `min_samples` retain undefined speed and stay blank in the
speed map. Empty-cell zeros have `sample_count = 0` and `valid = false`, which
distinguishes them from measured zero speeds. Velocity components remain undefined
in unsupported cells; there is no interpolation. The grid threshold does not
remove segments from the overall mean speed in `summary.json`.

### Calibration: convert pixels into physical units

| Parameter | Current value | Meaning |
| --- | --- | --- |
| `mm_per_pixel` | `0.0` | Millimeters represented by one original image pixel. `0` keeps positions in px and speeds in px/s; positive values produce mm and mm/s. |

Use a measured image scale: if 100 micrometers spans 500 pixels, set
`mm_per_pixel = 0.1 / 500 = 0.0002` (enter `0.0002` in TOML).
Calibration converts units; it is not a speed threshold. Detection size, linking
range, grid size and exclusion coordinates still use original pixels.

### Exclusion: ignore annotations or fixed regions

Masks are built from original frames before preprocessing. Detections near the
mask are also rejected to keep their detection apertures clear.

| Parameter | Current value | Meaning |
| --- | --- | --- |
| `overlay_colors` | `["red", "green"]` | Mask bright, saturated annotations of these colors on grayscale footage. Supported colors: `"red"`, `"green"`; `[]` disables color masking. |
| `padding` | `60` | Extra mask distance in original pixels around detected colored annotations; integer >= 0. Does not pad fixed rectangles. |
| `rectangles` | `[]` | Fixed excluded boxes, each `[left, top, right, bottom]` in original pixels, origin top-left. Right/bottom are exclusive; boxes must have positive area and stay inside the frame. |

For a fixed region, replace the `rectangles` line with coordinates measured on
your own video. Color masking is intended for annotations; it can also exclude
real colored objects.

## Read the results

### Files

| Output | Purpose |
| --- | --- |
| `summary.json` | Saved settings, source provenance, status, units, selected/candidate counts and overall statistics. |
| `speed_map.png` | Time-weighted mean individual particle speed in supported grid cells. |
| `velocity_vectors.png` | Time-weighted mean velocity components; arrow colors show mean particle speed. |
| `streamlines.png` | Streamlines of the mean velocity field, not individual particle paths. |
| `detection_preview.png` | Detections on the first processed frame. |
| `particle_properties.png` | Track median size versus brightness, colored by median track speed; rejected tracks are gray. |
| `particles.csv` | Every linked track, appearance/motion properties, selected counts and rejection reasons. Track speed properties describe all its measured segments. |
| `trajectories.csv` | All observed positions and properties; `selected` and `connect_from_frame` identify observations supporting accepted segments. |
| `velocity_segments.csv` | Displacement velocities, elapsed times, selected flags and rejection reasons. Use this file for the exact accepted movement population. |
| `frame_diagnostics.csv` | Candidate/detection counts and warnings per processed frame. |
| `velocity_field.csv` / `velocity_field.npz` | Grid coordinates, scalar mean speed, mean vector components, vector magnitude, sample counts, durations and validity. |
| `tracking.avi` | Replay of selected observations and connected movements; only saved when requested. |

The preview command writes its own detection-only CSV and JSON files, described
in the first-analysis steps. Layer comparisons write the two images described
above.

### What the speed numbers mean

Overall `mean_speed` is `sum(speed * dt_s) / sum(dt_s)` over selected movement
segments. Longer observed movements contribute more weight; particles with more
selected observation time contribute more. `mean_u` and `mean_v` use the same
weights. `median_speed` is the unweighted median of selected segment speeds.

Scalar speeds remain positive when particles move in opposing directions.
Mean velocity vectors can cancel. Therefore, mean individual particle speed and
the magnitude of the mean velocity vector can differ substantially.

Nonempty grid cells below `min_samples` do not appear in speed maps, but their
selected segments still contribute to overall statistics. Empty cells appear at
speed 0; those assigned zeros do not enter the overall speed statistics or layer
bar-chart means. Separate analysis maps use their own
color scales; compare the numeric scales. The stacked layer comparison uses
one shared color scale.

Pixel coordinates (`x_px`, `y_px`) start at the top-left, with y increasing down.
Converted positions and grid coordinates start at the bottom-left, with y
increasing up. Tracking speed describes projected 2D motion. Jitter, overlapping
spots and incorrect links can affect it; inspect the replay before interpretation.

### Status and existing output folders

| Status in `summary.json` | Meaning |
| --- | --- |
| `ok` | At least one grid cell has enough selected movement samples. |
| `no_detections` | No particle detections were available for tracking. |
| `no_selected_movement` | Detections exist, but no movement segments passed selection. |
| `insufficient_grid_samples` | Selected movements exist, but no grid cell meets the support threshold. |

Empty detections or strict selections still produce diagnostics and plots.
Speed maps show empty cells at 0; vector/streamline plots explain missing support.
Unavailable overall JSON statistics use `null`.

A folder already associated with another source video is rejected. Reusing the
same folder for the same video overwrites current outputs; older optional files
can remain. Use separate output folders for experiments, and check `summary.json`
for the current settings and replay information.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Cannot open `compare_layers.py` | Use `python -m particleflow.compare_layers`; the file is in `src/particleflow`, not the project root. |
| `No module named particleflow` | Activate `.venv` and run `python -m pip install -e ".[dev]"` from the project root. |
| Missing layers or old result format | Choose the parent containing all five layer folders, each with current PTV summary and grid files. |
| Too few detections | Inspect several previews; lower mass/signal thresholds or adjust preprocessing/aperture. Check exclusion masks. |
| Too many ambiguous links | Reduce `search_range`, raise mass/signal thresholds, or increase center separation. Validate retained particles in the replay. |
| Few selected movements | Inspect rejection reasons; review track length, visibility, appearance, speed and direction limits. |
| Blank maps or streamlines | Check selected counts, use larger grid cells or more source frames. Some sparse/zero velocity fields cannot support streamlines. |
| Cannot decode video | Confirm the path, supported extension and codec; use `fps_override` if source FPS metadata is missing or incorrect. |

For the exact command-line options:

~~~powershell
python main.py --help
python main.py analyze --help
python -m particleflow.compare_layers --help
~~~

## Demo and tests

~~~powershell
python main.py demo --output "data/raw/particles.avi"
python main.py analyze --video "data/raw/particles.avi" --stop-frame 0 --replay
python -m pytest
~~~

The synthetic demo contains several apparent sizes, brightnesses and speeds,
noise and short shimmer gaps. Use it to inspect the workflow rather than to
choose thresholds for an experimental recording.
