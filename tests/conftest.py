import cv2
import numpy as np
import pandas as pd
import pytest

from particleflow.config import (
    AppConfig,
    DetectionConfig,
    GridConfig,
    SelectionConfig,
    TrackingConfig,
)
from particleflow.tracking import TRACK_COLUMNS


@pytest.fixture
def tracking_config():
    return AppConfig(
        detection=DetectionConfig(diameter=15, min_mass=80, min_signal=4),
        tracking=TrackingConfig(search_range=6, memory=2),
        selection=SelectionConfig(min_track_length=3, min_observed_fraction=0.5),
        grid=GridConfig(cell_size_px=32, min_samples=1),
    )


@pytest.fixture
def noisy_frames():
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:96, :128]
    frames = []
    for frame in range(12):
        image = rng.normal(12, 2, (96, 128))
        # Fast large/bright particle drops out for two frames, then reappears.
        if frame not in (4, 5):
            amplitude = 210 if frame % 2 == 0 else 150
            image += amplitude * np.exp(-((xx - (25 + frame)) ** 2 + (yy - 32) ** 2) / (2 * 2.4 ** 2))  # noqa
        # Small, dim and stationary comparison particle.
        image += 100 * np.exp(-((xx - 90) ** 2 + (yy - 70) ** 2) / (2 * 1.3 ** 2))
        if frame == 7:
            image[50, 60] = 255
        raw = np.clip(image, 0, 255).astype(np.uint8)
        frames.append((frame, cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)))
    return frames


@pytest.fixture
def make_tracks():
    def build(specifications, fps=10, scale=1):
        records = []
        for particle, observations in specifications.items():
            for observation in observations:
                frame, x, y = observation[:3]
                size, brightness = observation[3:] if len(observation) > 3 else (2.0, 40.0)
                records.append({
                    "particle": particle, "source_frame": frame, "time_s": frame / fps,
                    "x_px": x, "y_px": y, "x": x * scale, "y": -y * scale,
                    "size_px": size, "brightness": brightness, "mass": 400, "signal": 20,
                    "peak_brightness": 200,
                })
        return pd.DataFrame(records, columns=TRACK_COLUMNS)
    return build


@pytest.fixture
def write_video(tmp_path, noisy_frames):
    def write(name="particles.avi", codec="MJPG", frames=None, fps=10):
        path = tmp_path / name
        source = noisy_frames if frames is None else frames
        height, width = source[0][1].shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if not writer.isOpened():
            pytest.skip(f"OpenCV encoder {codec} is unavailable")
        try:
            for _, image in source:
                writer.write(image)
        finally:
            writer.release()
        return path
    return write
