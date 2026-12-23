from dataclasses import replace

import numpy as np

from particleflow.config import CalibrationConfig, VideoConfig
from particleflow.selection import select_particles


def test_track_median_appearance_tolerates_one_dim_shimmer(make_tracks, tracking_config):
    tracks = make_tracks({
        0: [(0, 20, 40, 2, 50), (1, 21, 40, 2, 5), (2, 22, 40, 2, 50)],
        1: [(0, 70, 40, 4, 50), (1, 71, 40, 4, 50), (2, 72, 40, 4, 50)],
        2: [(0, 40, 70, 2, 10), (1, 41, 70, 2, 10), (2, 42, 70, 2, 10)],
    })
    config = replace(tracking_config, selection=replace(
        tracking_config.selection, min_size_px=1.5, max_size_px=3,
        min_brightness=30, max_brightness=80))
    annotated, particles, segments = select_particles(tracks, config, (96, 128))
    report = particles.set_index("particle")
    assert report.loc[0, "selected"]
    assert report.loc[1, "rejection_reason"] == "size"
    assert report.loc[2, "rejection_reason"] == "brightness"
    assert set(segments.loc[segments.selected, "particle"]) == {0}
    assert set(annotated.loc[annotated.selected, "particle"]) == {0}


def test_speed_filter_is_applied_before_averaging_and_does_not_bridge_rejections(make_tracks, tracking_config): #noqa
    tracks = make_tracks({0: [(0, 20, 40), (1, 21, 40), (2, 25, 40), (3, 26, 40)]})
    config = replace(tracking_config, selection=replace(
        tracking_config.selection, min_speed=5, max_speed=15))
    annotated, _, segments = select_particles(tracks, config, (96, 128))
    np.testing.assert_allclose(segments.speed, [10, 40, 10])
    assert segments.selected.tolist() == [True, False, True]
    assert annotated.connect_from_frame.tolist() == [-1, 0, -1, 2]


def test_track_median_speed_keeps_eligible_whole_trajectory(make_tracks, tracking_config):
    tracks = make_tracks({0: [(0, 20, 40), (1, 21, 40), (2, 25, 40), (3, 26, 40)]})
    config = replace(tracking_config, selection=replace(
        tracking_config.selection, min_speed=5, max_speed=15, speed_mode="track_median"))
    _, _, segments = select_particles(tracks, config, (96, 128))
    assert segments.selected.all()


def test_calibrated_speed_uses_elapsed_source_time_and_cartesian_y(make_tracks, tracking_config):
    tracks = make_tracks({0: [(4, 30, 50), (6, 32, 49), (8, 34, 48)]}, fps=20, scale=0.1)
    config = replace(tracking_config, video=VideoConfig(step=2),
                     calibration=CalibrationConfig(mm_per_pixel=0.1))
    _, _, segments = select_particles(tracks, config, (96, 128))
    np.testing.assert_allclose(segments.vx, 2)
    np.testing.assert_allclose(segments.vy, 1)
    np.testing.assert_allclose(segments.speed, np.sqrt(5))


def test_short_and_sparse_tracks_are_rejected(make_tracks, tracking_config):
    tracks = make_tracks({0: [(0, 20, 40), (1, 21, 40)],
                          1: [(0, 70, 40), (4, 71, 40), (8, 72, 40)]})
    _, report, segments = select_particles(tracks, tracking_config, (96, 128))
    report = report.set_index("particle")
    assert "short_track" in report.loc[0, "rejection_reason"]
    assert "low_visibility" in report.loc[1, "rejection_reason"]
    assert not segments.selected.any()


def test_inward_motion_optional_and_uses_original_pixel_coordinates(make_tracks, tracking_config):
    tracks = make_tracks({0: [(0, 5, 48), (1, 10, 48), (2, 15, 48)],
                          1: [(0, 120, 48), (1, 123, 48), (2, 126, 48)],
                          2: [(0, 55, 48), (1, 56, 48), (2, 57, 48)]}, scale=0.1)
    all_directions = replace(tracking_config, calibration=CalibrationConfig(mm_per_pixel=0.1))
    _, _, all_segments = select_particles(tracks, all_directions, (96, 128))
    assert set(all_segments.loc[all_segments.selected, "particle"]) == {0, 1, 2}
    inward = replace(all_directions, selection=replace(
        all_directions.selection, direction="inward", edge_fraction=0.2))
    _, _, selected = select_particles(tracks, inward, (96, 128))
    assert set(selected.loc[selected.selected, "particle"]) == {0}
