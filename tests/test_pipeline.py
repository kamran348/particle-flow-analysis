import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from particleflow.config import CalibrationConfig, VideoConfig
from particleflow.pipeline import export_tracking_flow, preview_detection, run_pipeline


def test_analysis_exports_same_selection_for_replay_grid_and_summary(
        tmp_path, write_video, tracking_config):
    video = write_video()
    config = replace(tracking_config, video=VideoConfig(path=video),
                     calibration=CalibrationConfig(mm_per_pixel=0.1))
    output = tmp_path / "analysis"
    summary = run_pipeline(config, output, replay=True)
    assert summary["status"] == "ok"
    assert summary["schema_version"] == 2
    assert summary["analysis_method"] == "ptv"
    assert summary["processed_frames"] == 12
    assert summary["velocity_unit"] == "mm/s"
    assert summary["tracked_particles"] > 0
    assert summary["source"]["absolute_path"] == str(video.resolve())
    assert summary["candidate_properties"]["median_size_px"]["median"] > 0
    saved = json.loads((output / "summary.json").read_text())
    assert saved == summary
    trajectories = pd.read_csv(output / "trajectories.csv")
    segments = pd.read_csv(output / "velocity_segments.csv")
    particles = pd.read_csv(output / "particles.csv")
    assert len(trajectories) == summary["detections"]
    assert int(trajectories.selected.sum()) == summary["selected_detections"]
    assert int(segments.selected.sum()) == summary["selected_segments"]
    assert int(particles.selected.sum()) == summary["tracked_particles"]
    assert set(segments.loc[segments.selected, "particle"]) == set(particles.loc[particles.selected, "particle"])   #noqa
    expected = np.average(segments.loc[segments.selected, "speed"],
                          weights=segments.loc[segments.selected, "dt_s"])
    assert summary["mean_speed"] == pytest.approx(expected)
    # Pixel and calibrated coordinates agree with a common bottom-left origin.
    np.testing.assert_allclose(trajectories.y, (96 - trajectories.y_px) * 0.1)
    for name in ("speed_map.png", "velocity_vectors.png", "streamlines.png",
                 "detection_preview.png", "particle_properties.png", "velocity_field.npz"):
        assert (output / name).stat().st_size > 0
    replay = cv2.VideoCapture(str(output / "tracking.avi"))
    try:
        assert replay.isOpened()
        assert replay.get(cv2.CAP_PROP_FPS) == pytest.approx(10)
        assert replay.get(cv2.CAP_PROP_FRAME_COUNT) == 12
    finally:
        replay.release()
    # Saved measurements suffice even if the input video is no longer available.
    video.rename(tmp_path / "moved.avi")
    reused = export_tracking_flow(output, tmp_path / "reused")
    assert reused["selected_segments"] == summary["selected_segments"]
    assert reused["mean_speed"] == pytest.approx(summary["mean_speed"])
    pd.testing.assert_frame_equal(
        pd.read_csv(output / "velocity_field.csv"),
        pd.read_csv(tmp_path / "reused" / "velocity_field.csv"),
    )
    # Refiltering can change speed selection without changing measured calibration.
    overrides = replace(config, selection=replace(config.selection, min_speed=1e6),
                        calibration=CalibrationConfig(mm_per_pixel=999))
    filtered = export_tracking_flow(output, tmp_path / "refiltered", selection_config=overrides)
    assert filtered["selection_reconfigured"]
    assert filtered["selected_segments"] == 0
    assert filtered["configuration"]["calibration"]["mm_per_pixel"] == 0.1


@pytest.mark.parametrize("reason", ["no_detections", "no_selected_movement", "insufficient_grid_samples"])  #noqa
def test_empty_selections_export_strict_json_and_explanatory_plots(
        tmp_path, write_video, tracking_config, reason):
    config = tracking_config
    frames = None
    if reason == "no_detections":
        frames = [(i, np.zeros((96, 128, 3), dtype=np.uint8)) for i in range(6)]
    elif reason == "no_selected_movement":
        config = replace(config, selection=replace(config.selection, min_speed=1e6))
    else:
        config = replace(config, grid=replace(config.grid, min_samples=1_000_000))
    path = write_video(frames=frames)
    config = replace(config, video=VideoConfig(path=path))
    output = tmp_path / reason
    result = run_pipeline(config, output)
    assert result["status"] == reason
    assert result["valid_vector_fraction"] == 0
    assert not result["streamlines_drawn"]
    if reason != "insufficient_grid_samples":
        assert result["mean_speed"] is None
        assert result["tracked_particles"] == 0
    # Reject nonstandard JSON constants such as NaN or Infinity.
    def invalid(value):
        raise AssertionError(value)
    json.loads((output / "summary.json").read_text(), parse_constant=invalid)
    assert (output / "speed_map.png").is_file()
    assert pd.read_csv(output / "velocity_segments.csv").selected.sum() == result["selected_segments"]  #noqa
    field = pd.read_csv(output / "velocity_field.csv")
    empty = field.sample_count == 0
    assert (field.loc[empty, "mean_particle_speed"] == 0).all()
    assert not field.loc[empty, "valid"].any()
    assert field.loc[empty, ["u", "v", "vector_speed"]].isna().all().all()
    if reason == "insufficient_grid_samples":
        assert field.loc[~empty, "mean_particle_speed"].isna().all()
    with np.load(output / "velocity_field.npz") as saved_field:
        assert (saved_field["mean_particle_speed"][saved_field["sample_count"] == 0] == 0).all()


def test_source_mismatch_cannot_silently_overwrite_existing_run(tmp_path, write_video, tracking_config):    #noqa
    first = write_video("first.avi")
    second = write_video("second.avi")
    output = tmp_path / "results"
    run_pipeline(replace(tracking_config, video=VideoConfig(path=first)), output)
    previous = (output / "summary.json").read_bytes()
    with pytest.raises(ValueError, match="different video"):
        run_pipeline(replace(tracking_config, video=VideoConfig(path=second)), output)
    assert (output / "summary.json").read_bytes() == previous


def test_preview_exports_measurements_and_single_frame_diagnostics(tmp_path, write_video, tracking_config): #noqa
    video = write_video()
    config = replace(tracking_config, video=VideoConfig(path=video))
    output = tmp_path / "preview"
    summary = preview_detection(config, output, frame_index=3)
    detections = pd.read_csv(output / "detections.csv")
    assert summary["source_frame"] == 3
    assert len(detections) == summary["detections"] > 0
    assert summary["property_distributions"]["brightness"]["median"] > 0
    assert (output / "detection_summary.json").is_file()
    with pytest.raises(ValueError, match="No readable"):
        preview_detection(config, output, frame_index=1000)


def test_cli_batch_supports_mixed_containers_and_separate_outputs(tmp_path, write_video):
    first = write_video("first.avi")
    second = write_video("second.mp4", codec="mp4v")
    output = tmp_path / "batch"
    result = subprocess.run(
        [sys.executable, "-B", "main.py", "analyze", "--video", str(first), str(second),
         "--output", str(output), "--stop-frame", "8"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("first", "second"):
        summary = json.loads((output / name / "summary.json").read_text())
        assert Path(summary["video"]).stem == name
        assert summary["processed_frames"] == 8
