# ParticleFlow

Measure visible particles in noisy AVI, MP4 and WMV videos using particle tracking
velocimetry (PTV). Select particles by **apparent size, brightness and speed**, then
create a speed map, velocity vectors, streamlines and a JSON summary from the same
selected movements.

The workflow is: denoise each frame, detect bright spots, link them across frames,
measure appearance and motion, select particles, and average their movements on
a spatial grid. PIV and the old strict consistency-window mode have been removed.
Existing result folders and source videos are not migrated or modified.

## Setup

Python 3.11 or newer. From the project root in PowerShell:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
~~~

Trackpy is now a required dependency. OpenPIV is no longer required. An existing
environment that already has Trackpy can run the new workflow immediately.

OpenCV decodes AVI, MP4 and WMV. A container extension does not guarantee that its
particular codec is available; unreadable files produce an explicit decoding error.
Timing uses the source frame indices and reported constant FPS, or fps_override.
For variable-frame-rate recordings, convert to constant frame rate before making
quantitative speed comparisons.

## First inspect a frame

Edit configs/default.toml to set video.path. Keep a short stop_frame while tuning.

~~~powershell
python main.py preview --config configs/default.toml
python main.py preview --config configs/default.toml --frame 50
~~~

By default this writes results/<video stem>/preview/:

- detection_preview.png: raw and enhanced images with candidate centers.
- detections.csv: apparent size, processed brightness measures and raw brightness.
- detection_summary.json: min, percentile and median measurements for setting bounds.

Preview detects candidates only; it cannot judge speed or persistence on one frame.
Use several source frames to check that dim and shimmering particles remain detectable.

## Run analysis

~~~powershell
python main.py analyze --config configs/default.toml
~~~

Outputs default to results/<video stem>/. The input and destination are printed
before processing, and the JSON records the absolute source path and full settings.
An output folder already associated with a different video is rejected.

Override the input and destination without editing TOML:

~~~powershell
python main.py analyze --config configs/default.toml --video "data/raw/example.mp4" --output results/example
~~~

Add a replay of selected particles:

~~~powershell
python main.py analyze --config configs/default.toml --replay
~~~

The track command is an alias that always includes the replay and flow outputs:

~~~powershell
python main.py track --config configs/default.toml --flow
~~~

Both commands use video.step, normally 1. --step and --stop-frame explicitly
override the config. There is no separate --track switch and no separate PIV mode.

Analyze several videos using the same settings:

~~~powershell
python main.py analyze --config configs/default.toml --video "data/raw/a.avi" "data/raw/b.mp4" "data/raw/c.wmv" --output results/comparison
python main.py analyze --config configs/default.toml --video "data/raw/TACSI 3/*.avi" --output results/TACSI_3
~~~

Each video gets a subfolder. Duplicate filename stems receive suffixes. Batch
processing continues if one video fails and returns a nonzero exit code afterward.
Use separate config files when videos need different detection apertures or linking
ranges. If magnification differs, each video also needs its own measured calibration.

## Noise, shimmer and detection

[preprocessing] controls changes to the images used for detection:

- median_size: odd median-filter width; suppresses isolated pixel noise. 0 disables.
  A width too large removes small particles.
- gaussian_sigma: mild spatial smoothing; 0 disables.
- background_size: optional morphological background removal. Use an odd width
  much larger than particle images; 0 disables it.
- clahe_clip_limit: optional local contrast enhancement; 0 disables it. It can
  amplify noise, so check the preview.

Trackpy also applies its own bandpass background subtraction.

[detection] controls candidate detection:

- diameter: odd detection-aperture width in pixels, slightly larger than the largest
  spot to measure. This is not a measured physical particle diameter.
- min_mass: minimum integrated brightness after preprocessing and Trackpy's
  background subtraction. Lower values retain dim spots and more noise.
- min_signal: minimum peak signal after Trackpy preprocessing.
- separation: minimum center-to-center spacing in pixels. 0 uses diameter + 1.
  Large apertures/default separation can merge or suppress nearby particles.

No single preset will correctly identify every noisy recording. Tune from previews
and validate tracks visually. The default mass setting is a starting point for the
currently selected TACSI clip, not an automatic noise classifier.

[tracking] controls linking:

- search_range: maximum displacement in original pixels between processed frames.
  It is independent of mm_per_pixel. Raise for faster motion; excessive values
  can link different particles or create ambiguous dense subnetworks.
- memory: number of missing processed frames allowed before losing an ID.
  The default 3 tolerates short shimmer dropouts. The search radius is not
  automatically enlarged across a gap.

Speed always uses actual elapsed source time, including missed frames. No particle
positions are fabricated in missing frames. A gap segment measures average speed
between its observed endpoints; it does not resolve motion during the gap.
The replay draws no trail through missing frames.

## Select particles

All selection settings live in [selection]. Size and brightness bounds use
**track medians**, so one dim or unusually shaped observation does not reject a
whole particle.

- min_track_length: minimum observed detections, not total elapsed frames.
- min_observed_fraction: detections divided by the possible processed frames
  between that track's first and last observation.
- min_size_px / max_size_px: Trackpy's apparent radius of gyration in pixels,
  measured on the enhanced/background-subtracted spot. It is not a geometric
  radius or diameter and is not a physical particle-size measurement.
- min_brightness / max_brightness: median raw grayscale mean intensity within
  the circular diameter-wide aperture, on a 0-255 scale. Raw brightness is
  measured before denoising/CLAHE. Changing aperture, exposure or background
  changes the interpretation of this measurement.
- min_speed / max_speed: speed range, inclusive. Units are px/s without
  calibration, or mm/s when calibration.mm_per_pixel > 0.
- speed_mode = "segment": each observed displacement must satisfy the speed range.
  A track can contribute during fast intervals and be excluded during slow ones.
- speed_mode = "track_median": the median displacement speed selects the entire
  otherwise eligible track. Individual speeds outside that range are retained.

A maximum size or speed of 0 disables that upper bound. Default appearance and
speed ranges allow all detected track properties; persistent tracks still need
to pass the length and visibility checks.

For example, replace the relevant lines inside the existing [selection] section
to select a measured population (these are example thresholds, not a calibration):

~~~toml
min_size_px = 2.0
max_size_px = 4.5
min_brightness = 10.0
max_brightness = 100.0
min_speed = 1.0
max_speed = 20.0
speed_mode = "segment"
~~~

The particle_properties.png plot shows track median size versus brightness,
colored by median track speed; rejected tracks are gray. particles.csv includes
every track and selection reasons. velocity_segments.csv records the exact
accepted/rejected displacements. Run different configs into separate output
folders to compare size, brightness or speed populations.

Optional inward selection:

~~~toml
direction = "inward"
edge_fraction = 0.2
~~~

This retains movements starting in the outer 20% edge bands and ending closer
to the geometric image center. Set edge_fraction = 0.0 to allow inward motion
anywhere. It selects movement intervals, not a particle's entire later trajectory
just because it entered from an edge. direction = "all" is the default.

[exclusion] can remove fixed rectangles and red/green annotations on grayscale
footage. Original colors are checked before enhancement. Detections whose
apertures touch the mask are excluded before linking.

## Calibration and interpretation

mm_per_pixel converts position and speed units; it is never a speed threshold.
Set it from a measured image scale. For example, 100 micrometers spanning 500
pixels gives 0.1 / 500 = 0.0002 mm/px. Leave 0 when unknown.

[grid] sets cell_size_px and min_samples. Nonoverlapping uniform cells cover the
entire frame; actual cell width/height may be slightly smaller to fit the image.
Each selected displacement contributes at its midpoint, weighted by elapsed time.
The default 128 px cells give sparse tracks more support; decrease the size only
when enough particles are available to resolve finer spatial structure.

- speed_map.png shows mean individual particle speed in each supported cell.
  Opposite directions do not cancel.
- velocity_vectors.png shows the mean velocity components. Opposing directions
  can cancel here. Arrows are automatically scaled and colors show mean speed.
- streamlines.png follows the mean velocity field. These are not individual
  paths. Sparse/zero fields may not support streamlines; the image and JSON say so.

Missing/unsupported cells stay empty; there is no spatial interpolation or invented
velocity. Larger cells or more source frames can improve coverage. Colorbars use
each run's values: compare numeric scales, not colors alone.

Noise and localization jitter can create apparent motion even for stationary
particles. Size, persistence and speed gates help reject it but do not prove
particle identity. Validate the replay and inspect the raw video. Crossing,
overlapping and unresolved spots can break or switch IDs. Measurements describe
2D projected tracer motion, not physical particle diameter or 3D fluid velocity.

## Outputs

Every completed analysis writes:

- summary.json: status, provenance, all settings, selected/candidate counts, speed
  statistics, property distributions, units and plot interpretation.
- speed_map.png, velocity_vectors.png, streamlines.png.
- detection_preview.png: first processed frame.
- particle_properties.png: size/brightness/speed comparison.
- particles.csv: every linked track, appearance and speed statistics, selection reasons.
- trajectories.csv: all observed positions and properties; selected and
  connect_from_frame identify observations supporting accepted segments.
- velocity_segments.csv: actual displacement velocities, gap durations, selection reasons.
- frame_diagnostics.csv: candidate/detection counts and warnings per processed frame.
- velocity_field.csv / velocity_field.npz: mean scalar speed, vector components,
  vector magnitude, sample counts, observed durations and validity.
- tracking.avi: only when replay is requested.

Empty detections or overly strict filters still produce the JSON, diagnostics and
annotated empty plots. JSON uses null, never NaN, for unavailable speed statistics.
status distinguishes no_detections, no_selected_movement,
insufficient_grid_samples and ok. A selection with fewer than two readable source
frames is an input error.

Global mean speed/u/v use all selected movement segments, weighted by elapsed time.
Median speed is the unweighted median of selected segment speeds. Grid cells below
min_samples do not appear in plots but their selected segments still contribute
to global particle statistics.

Recreate flow outputs from a new saved run without detecting again or needing
the original video:

~~~powershell
python main.py flow --tracking-dir results/example --output results/example_reused
~~~

To change the selection thresholds or grid without redetecting particles:

~~~powershell
python main.py flow --tracking-dir results/example --config configs/default.toml --output results/example_refiltered
~~~

Without --config this reuses the saved configuration. With --config, only
[selection] and [grid] are replaced; the saved source, calibration, detections
and linking are preserved. To change detection or linking, analyze the video again.
Older PIV or
tracking folders do not contain the new appearance measurements; analyze their
source videos again. Existing old files can remain beside new outputs when a
folder is reused; summary.json describes the current run's replay and configuration.

## Synthetic example and tests

~~~powershell
python main.py demo --output data/raw/particles.avi
python main.py analyze --video data/raw/particles.avi --stop-frame 0 --replay
python -m pytest
~~~

The demo contains several apparent sizes, brightnesses and speeds, random noise,
and short shimmer gaps. Use it to check the workflow, not to choose thresholds
for an experimental recording.
