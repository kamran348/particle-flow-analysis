from dataclasses import replace

import numpy as np
import pytest

from particleflow.config import PreprocessingConfig
from particleflow.selection import select_particles
from particleflow.tracking import detect_particles, track_particles


def test_noise_and_shimmer_preserve_identity_and_actual_gap_timing(noisy_frames, tracking_config):
    tracks, diagnostics = track_particles(noisy_frames, 10, tracking_config)
    particles = tracks.groupby("particle").x_px.median()
    moving_id = particles.index[np.argmin(abs(particles.to_numpy() - 30))]
    moving = tracks.loc[tracks.particle == moving_id].sort_values("source_frame")
    assert moving.source_frame.tolist() == [0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
    assert len(diagnostics) == 12
    _, report, segments = select_particles(tracks, tracking_config, (96, 128))
    measured = segments.loc[segments.particle == moving_id]
    gap = measured.loc[(measured.start_frame == 3) & (measured.end_frame == 6)].iloc[0]
    assert gap.dt_s == pytest.approx(0.3)
    assert gap.vx == pytest.approx(10, abs=1)
    assert abs(gap.vy) < 1
    assert bool(report.set_index("particle").loc[moving_id, "selected"])


def test_raw_brightness_is_not_measured_after_contrast_enhancement(tracking_config):
    yy, xx = np.mgrid[:96, :96]
    image = np.clip(25 + 160 * np.exp(-((xx - 40) ** 2 + (yy - 45) ** 2) / 8), 0, 255).astype(np.uint8) #noqa
    base = replace(tracking_config, preprocessing=PreprocessingConfig(
        median_size=0, gaussian_sigma=0))
    enhanced = replace(base, preprocessing=replace(base.preprocessing, clahe_clip_limit=2))
    first, _ = detect_particles(image, base)
    second, _ = detect_particles(image, enhanced)
    a = first.iloc[np.argmin((first.x - 40) ** 2 + (first.y - 45) ** 2)]
    b = second.iloc[np.argmin((second.x - 40) ** 2 + (second.y - 45) ** 2)]
    assert a.brightness == pytest.approx(b.brightness, abs=0.1)
    assert a.peak_brightness == b.peak_brightness == image.max()
    assert a.signal != pytest.approx(b.signal)


def test_empty_detections_are_reported_without_repeated_warning(tracking_config):
    black = np.zeros((96, 128, 3), dtype=np.uint8)
    tracks, report = track_particles([(0, black), (1, black)], 10, tracking_config)
    assert tracks.empty
    assert report.detections.tolist() == [0, 0]
    assert report.warning.str.len().gt(0).all()


def test_memory_limit_breaks_identity_when_particle_is_gone_too_long(noisy_frames, tracking_config):
    short_memory = replace(tracking_config, tracking=replace(tracking_config.tracking, memory=0))
    tracks, _ = track_particles(noisy_frames, 10, short_memory)
    fast = tracks.loc[tracks.x_px < 60]
    assert fast.loc[fast.source_frame == 3, "particle"].iloc[0] != fast.loc[fast.source_frame == 6, "particle"].iloc[0] #noqa


def test_apparent_size_and_brightness_distinguish_populations(noisy_frames, tracking_config):
    tracks, _ = track_particles(noisy_frames, 10, tracking_config)
    large = tracks.loc[tracks.x_px < 60]
    small = tracks.loc[tracks.x_px > 70]
    assert large.size_px.median() > small.size_px.median()
    assert large.brightness.median() > small.brightness.median()
