"""Bin measured particle movements without interpolating missing observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import GridConfig


@dataclass
class VelocityField:
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    mean_speed: np.ndarray
    sample_count: np.ndarray
    duration_s: np.ndarray
    valid: np.ndarray
    position_unit: str
    velocity_unit: str


def grid_segments(segments: pd.DataFrame, image_shape: tuple[int, int],
                  config: GridConfig, mm_per_pixel: float = 0.0) -> VelocityField:
    """Time-weight segment velocities and scalar speeds at displacement midpoints.

    Uniform cells cover the entire image. Their actual size is <= cell_size_px.
    Mean speed is mean(|velocity|), not |mean(velocity)|: opposite flows do not cancel.
    Empty cells store zero scalar speed and remain invalid for velocity estimates.
    Nonempty cells below min_samples retain undefined speed.
    """
    height, width = image_shape
    ny, nx = int(np.ceil(height / config.cell_size_px)), int(np.ceil(width / config.cell_size_px))
    cell_width, cell_height = width / nx, height / ny
    scale = mm_per_pixel or 1.0
    x, y = np.meshgrid((np.arange(nx) + 0.5) * cell_width * scale,
                        (height - (np.arange(ny) + 0.5) * cell_height) * scale)
    counts = np.zeros((ny, nx), dtype=np.int64)
    duration = np.zeros((ny, nx), dtype=float)
    sums = [np.zeros((ny, nx), dtype=float) for _ in range(3)]
    accepted = segments.loc[segments.selected.astype(bool)]
    if not accepted.empty:
        good = np.isfinite(accepted[["x_px", "y_px", "vx", "vy", "speed", "dt_s"]].to_numpy(float)).all(axis=1) #noqa
        accepted = accepted.loc[good & (accepted.dt_s > 0)]
        accepted = accepted.loc[(accepted.x_px >= 0) & (accepted.x_px < width)
                                & (accepted.y_px >= 0) & (accepted.y_px < height)]
        ix = np.floor(accepted.x_px.to_numpy(float) / cell_width).astype(int)
        iy = np.floor(accepted.y_px.to_numpy(float) / cell_height).astype(int)
        weights = accepted.dt_s.to_numpy(float)
        np.add.at(counts, (iy, ix), 1)
        np.add.at(duration, (iy, ix), weights)
        for result, name in zip(sums, ("vx", "vy", "speed"), strict=False):
            np.add.at(result, (iy, ix), accepted[name].to_numpy(float) * weights)
    valid = (counts >= config.min_samples) & (duration > 0)
    u, v, speed = [np.divide(total, duration, out=np.full_like(total, np.nan), where=valid)
                   for total in sums]
    # Counts and validity distinguish empty-cell zeros from measured zero speed.
    speed[counts == 0] = 0.0
    return VelocityField(x, y, u, v, speed, counts, duration, valid,
                         "mm" if mm_per_pixel else "px", "mm/s" if mm_per_pixel else "px/s")
