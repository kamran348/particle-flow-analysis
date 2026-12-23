"""One particle-tracking pipeline for analysis, replay and saved-track reuse."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .analysis import summarize_field
from .config import AppConfig, config_from_dict
from .plotting import save_detection_preview, save_particle_properties, save_plots
from .ptv import grid_segments
from .selection import select_particles
from .tracking import TRACK_COLUMNS, detect_particles, track_particles
from .tracking_video import save_tracking_video
from .video import get_video_info, iter_frames


def _write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def _property_summary(particles: pd.DataFrame) -> dict:
    result = {}
    for name in ("median_size_px", "median_brightness", "median_speed"):
        values = particles[name].dropna().to_numpy(float)
        values = values[np.isfinite(values)]
        result[name] = dict(zip(("min", "p10", "median", "p90", "max"),
                                map(float, np.percentile(values, [0, 10, 50, 90, 100])),
                                strict=False)) if len(values) else None
    return result


def _rejections(table: pd.DataFrame) -> dict:
    return dict(Counter(reason for text in table.rejection_reason.fillna("")
                        for reason in text.split(";") if reason))


def _output_folder(output_dir: str | Path, video: Path) -> Path:
    output = Path(output_dir)
    summary = output / "summary.json"
    if summary.exists():
        with summary.open(encoding="utf-8") as handle:
            previous = json.load(handle)
        previous_video = previous.get("source", {}).get("absolute_path", previous.get("video"))
        if previous_video and Path(previous_video).resolve() != video.resolve():
            raise ValueError(f"{output} contains results for a different video."
                             "Choose another --output folder.")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _export(config: AppConfig, output: Path, tracks: pd.DataFrame,
            source: dict, diagnostics: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    shape = (source["height"], source["width"])
    annotated, particles, segments = select_particles(tracks, config, shape)
    annotated.to_csv(output / "trajectories.csv", index=False)
    particles.to_csv(output / "particles.csv", index=False)
    segments.to_csv(output / "velocity_segments.csv", index=False)
    diagnostics.to_csv(output / "frame_diagnostics.csv", index=False)
    field = grid_segments(segments, shape, config.grid, config.calibration.mm_per_pixel)
    plots = save_plots(field, output, Path(config.video.path).name)
    save_particle_properties(particles, output, field.velocity_unit)
    np.savez_compressed(
        output / "velocity_field.npz", x=field.x, y=field.y, u=field.u, v=field.v,
        mean_particle_speed=field.mean_speed, vector_speed=np.hypot(field.u, field.v),
        sample_count=field.sample_count, duration_s=field.duration_s, valid=field.valid,
    )
    pd.DataFrame({
        "x": field.x.ravel(), "y": field.y.ravel(), "u": field.u.ravel(),
        "v": field.v.ravel(), "mean_particle_speed": field.mean_speed.ravel(),
        "vector_speed": np.hypot(field.u, field.v).ravel(),
        "sample_count": field.sample_count.ravel(), "duration_s": field.duration_s.ravel(),
        "valid": field.valid.ravel(),
    }).to_csv(output / "velocity_field.csv", index=False)
    selected_segments = int(segments.selected.astype(bool).sum())
    if tracks.empty:
        status = "no_detections"
    elif selected_segments == 0:
        status = "no_selected_movement"
    elif not field.valid.any():
        status = "insufficient_grid_samples"
    else:
        status = "ok"
    notes = []
    if config.calibration.mm_per_pixel == 0:
        notes.append("Uncalibrated: positions are px and speeds are px/s.")
    if not diagnostics.empty and (diagnostics.detections == 0).any():
        notes.append("Some processed frames have no detections; inspect frame_diagnostics.csv.")
    if status != "ok":
        notes.append("Inspect particles.csv, velocity_segments.csv and "
                    "the original detection preview;"
                     "adjust detection, selection or grid settings.")
    if not plots["streamlines_drawn"]:
        notes.append("The measured grid cannot support streamlines; "
        "missing cells are not interpolated.")
    summary = {
        "schema_version": 2, "software_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(),
        "status": status, "video": str(config.video.path), "source": source,
        "analysis_method": "ptv", "time_averaged": True,
        "fps": source["fps"], "processed_frames": len(diagnostics),
        "first_source_frame": int(diagnostics.source_frame.min()) if len(diagnostics) else None,
        "last_source_frame": int(diagnostics.source_frame.max()) if len(diagnostics) else None,
        "candidate_particles": len(particles), "detections": len(tracks),
        "tracked_particles": int(particles.selected.astype(bool).sum()),
        "selected_detections": int(annotated.selected.sum()),
        "candidate_segments": len(segments), "selected_segments": selected_segments,
        "candidate_properties": _property_summary(particles),
        "selected_properties": _property_summary(particles.loc[particles.selected.astype(bool)]),
        "particle_rejection_counts": _rejections(particles),
        "segment_rejection_counts": _rejections(segments),
        "coordinate_system": {"pixel_positions": "Origin top-left, +x right, +y down.",
                              "calibrated_positions_and_grid": "Origin bottom-left, +x right, +y up."},     #noqa
        "appearance_selection": "Median appearance over each track; apparent size is radius of gyration in px. "    #noqa
                                "Brightness is mean raw grayscale intensity in a circular detection aperture.",     #noqa
        "configuration": config.to_dict(), "notes": notes,
        **summarize_field(field, segments), **plots,
    }
    return summary, annotated


def run_pipeline(config: AppConfig, output_dir: str | Path, *,
                 replay: bool = False, trail_length: int = 20) -> dict:
    config.validate()
    if trail_length < 1:
        raise ValueError("trail_length must be >= 1")
    info = get_video_info(config.video)
    output = _output_folder(output_dir, config.video.path)
    path = Path(config.video.path).resolve()
    stat = path.stat()
    source = {
        "absolute_path": str(path), "size_bytes": stat.st_size,
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
        "fps": info.fps, "frame_count": info.frame_count,
        "width": info.width, "height": info.height,
    }
    print(f"Input: {path}\nOutput: {output.resolve()}", flush=True)

    def preview(frame, features):
        save_detection_preview(frame, features, config, output / "detection_preview.png",
                               f"{path.name} | source frame {config.video.start_frame}")

    frames = iter_frames(config.video)
    try:
        tracks, diagnostics = track_particles(frames, info.fps, config, preview=preview)
    finally:
        frames.close()
    if len(diagnostics) < 2:
        raise ValueError("Select at least two readable frames. Check video.start_frame/stop_frame/step.")   #noqa
    summary, annotated = _export(config, output, tracks, source, diagnostics)
    summary["replay"] = None
    if replay:
        save_tracking_video(
            iter_frames(config.video), annotated, output / "tracking.avi", info.fps,
            config.detection, config.calibration.mm_per_pixel,
            step=config.video.step, trail_length=trail_length,
        )
        summary["replay"] = {"path": "tracking.avi", "playback_fps": info.fps / config.video.step,
                             "trail_length": trail_length, "selection": "Selected movements only."}
    _write_json(output / "summary.json", summary)
    print(f"Selected {summary['tracked_particles']} / {summary['candidate_particles']} particles, "
          f"{summary['selected_segments']} movement segments. Status: {summary['status']}", flush=True)     #noqa
    return summary


def export_tracking_flow(tracking_dir: str | Path, output_dir: str | Path, *,
                         selection_config: AppConfig | None = None) -> dict:
    """Reuse measurements, optionally changing selection and grid only."""
    tracking_dir = Path(tracking_dir)
    with (tracking_dir / "summary.json").open(encoding="utf-8") as handle:
        saved = json.load(handle)
    if saved.get("schema_version") != 2:
        raise ValueError("Saved-track reuse requires a new PTV run (schema_version = 2).")
    config = config_from_dict(saved["configuration"])
    if selection_config is not None:
        selection_config.validate()
        config = replace(config, selection=selection_config.selection, grid=selection_config.grid)
    tracks = pd.read_csv(tracking_dir / "trajectories.csv")
    missing = set(TRACK_COLUMNS) - set(tracks.columns)
    if missing:
        raise ValueError(f"Saved trajectories are missing columns: {sorted(missing)}")
    tracks = tracks[TRACK_COLUMNS]
    diagnostics = pd.read_csv(tracking_dir / "frame_diagnostics.csv").fillna({"warning": ""})
    output = _output_folder(output_dir, config.video.path)
    summary, _ = _export(config, output, tracks, saved["source"], diagnostics)
    summary["trajectory_source"] = str((tracking_dir / "trajectories.csv").resolve())
    summary["selection_reconfigured"] = selection_config is not None
    summary["replay"] = None
    _write_json(output / "summary.json", summary)
    return summary


def preview_detection(config: AppConfig, output_dir: str | Path, frame_index: int | None = None) -> dict:   #noqa
    config.validate()
    info = get_video_info(config.video)
    index = config.video.start_frame if frame_index is None else frame_index
    if index < 0:
        raise ValueError("--frame must be >= 0")
    selected = replace(config.video, start_frame=index, stop_frame=index + 1, step=1)
    frames = iter_frames(selected)
    try:
        record = next(frames, None)
    finally:
        frames.close()
    if record is None:
        raise ValueError(f"No readable source frame {index}")
    _, frame = record
    features, diagnostic = detect_particles(frame, config)
    output = _output_folder(output_dir, config.video.path)
    features.to_csv(output / "detections.csv", index=False)
    save_detection_preview(frame, features, config, output / "detection_preview.png",
                           f"{Path(config.video.path).name} | source frame {index}")
    properties = {}
    for name in ("size_px", "brightness", "mass", "signal"):
        values = features[name].to_numpy(float)
        properties[name] = {key: float(value) for key, value in
                            zip(("min", "p10", "median", "p90", "max"),
                                np.percentile(values, [0, 10, 50, 90, 100]),strict=False)} if len(values) else None  #noqa
    summary = {"video": str(config.video.path), "source_frame": index,
               "fps": info.fps, **diagnostic, "property_distributions": properties,
               "configuration": config.to_dict()}
    _write_json(output / "detection_summary.json", summary)
    return summary
