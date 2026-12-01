"""Reproducible demo with several sizes, brightnesses, speeds and short dropouts."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def create_demo_video(
    path: str | Path, *, width: int = 320, height: int = 240, n_frames: int = 60,
    n_particles: int = 24, fps: float = 30.0, seed: int = 42,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"Cannot create demo video: {path}")
    rng = np.random.default_rng(seed)
    positions = rng.uniform([15, 15], [width - 15, height - 15], (n_particles, 2))
    yy, xx = np.mgrid[:height, :width]
    try:
        for frame in range(n_frames):
            image = rng.normal(15, 3, (height, width))
            for particle, (x0, y0) in enumerate(positions):
                if (frame + particle * 3) % 23 in (8, 9):
                    continue
                group = particle % 3
                speed = (0.25, 0.7, 1.3)[group]
                sigma = (1.3, 2.0, 2.7)[group]
                amplitude = (100, 160, 220)[group] * (0.8 + 0.2 * np.cos(frame + particle))
                x = (x0 + speed * frame - 10) % (width - 20) + 10
                y = (y0 - 0.2 * frame - 10) % (height - 20) + 10
                image += amplitude * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
            gray = np.clip(image, 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    return path
