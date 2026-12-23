"""Select coherent tracks by appearance, then select measured movement segments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AppConfig

SEGMENT_COLUMNS = ["particle", "start_frame", "end_frame", "dt_s", "start_x_px",
                   "start_y_px", "end_x_px", "end_y_px", "x_px", "y_px",
                   "vx", "vy", "speed", "selected", "rejection_reason"]
PARTICLE_COLUMNS = ["particle", "detections", "first_frame", "last_frame",
                    "observed_fraction", "median_size_px", "median_brightness",
                    "median_mass", "median_speed", "mean_speed", "max_speed",
                    "selected_segments", "selected", "rejection_reason"]


def select_particles(tracks: pd.DataFrame, config: AppConfig,
                     image_shape: tuple[int, int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:  #noqa
    """Never delete observations before calculating displacement and actual elapsed time."""
    annotated = tracks.copy()
    annotated["selected"] = False
    annotated["connect_from_frame"] = -1
    if tracks.empty:
        return (annotated,
                pd.DataFrame(columns=PARTICLE_COLUMNS),
                pd.DataFrame(columns=SEGMENT_COLUMNS))

    s = config.selection
    height, width = image_shape
    particles, segments = [], []
    selected_indices, connections = set(), {}
    for particle, rows in tracks.groupby("particle", sort=True):
        rows = rows.sort_values("source_frame")
        first_frame, last_frame = int(rows.source_frame.min()), int(rows.source_frame.max())
        expected = (last_frame - first_frame) // config.video.step + 1
        fraction = len(rows) / expected
        size = float(rows.size_px.median())
        brightness = float(rows.brightness.median())
        reasons = []
        if len(rows) < s.min_track_length:
            reasons.append("short_track")
        if fraction < s.min_observed_fraction:
            reasons.append("low_visibility")
        if size < s.min_size_px or (s.max_size_px and size > s.max_size_px):
            reasons.append("size")
        if not s.min_brightness <= brightness <= s.max_brightness:
            reasons.append("brightness")
        a = rows.iloc[:-1].reset_index(drop=True)
        b = rows.iloc[1:].reset_index(drop=True)
        dt = b.time_s.to_numpy(float) - a.time_s.to_numpy(float)
        if np.any(dt <= 0):
            raise ValueError("Particle observations must have increasing source times")
        vx = (b.x.to_numpy(float) - a.x.to_numpy(float)) / dt
        vy = (b.y.to_numpy(float) - a.y.to_numpy(float)) / dt
        speed = np.hypot(vx, vy)
        median_speed = float(np.median(speed)) if len(speed) else None
        track_speed_ok = (median_speed is not None and median_speed >= s.min_speed
                          and (not s.max_speed or median_speed <= s.max_speed))
        if s.speed_mode == "track_median" and not track_speed_ok:
            reasons.append("speed")
        accepted = 0
        row_indices = rows.index.to_numpy()
        for i in range(len(a)):
            reject = reasons.copy()
            if not np.isfinite([vx[i], vy[i], speed[i], dt[i]]).all():
                reject.append("nonfinite_velocity")
            gap = int(b.source_frame[i] - a.source_frame[i])
            if gap > (config.tracking.memory + 1) * config.video.step:
                reject.append("long_gap")
            if s.speed_mode == "segment" and (speed[i] < s.min_speed
                    or (s.max_speed and speed[i] > s.max_speed)):
                reject.append("speed")
            ax, ay = float(a.x_px[i]), float(a.y_px[i])
            bx, by = float(b.x_px[i]), float(b.y_px[i])
            if s.direction == "inward":
                cx, cy = (width - 1) / 2, (height - 1) / 2
                if (bx - cx) ** 2 + (by - cy) ** 2 >= (ax - cx) ** 2 + (ay - cy) ** 2:
                    reject.append("direction")
                f = s.edge_fraction
                if f and not (ax < f * width or ax > (1 - f) * width
                              or ay < f * height or ay > (1 - f) * height):
                    reject.append("outside_edge_band")
            selected = not reject
            start, end = int(a.source_frame[i]), int(b.source_frame[i])
            segments.append({"particle": int(particle), "start_frame": start,
                             "end_frame": end, "dt_s": float(dt[i]),
                             "start_x_px": ax, "start_y_px": ay,
                             "end_x_px": bx, "end_y_px": by,
                             "x_px": (ax + bx) / 2, "y_px": (ay + by) / 2,
                             "vx": float(vx[i]), "vy": float(vy[i]), "speed": float(speed[i]),
                             "selected": selected, "rejection_reason": ";".join(reject)})
            if selected:
                accepted += 1
                selected_indices.update([row_indices[i], row_indices[i + 1]])
                connections[row_indices[i + 1]] = start
        particles.append({"particle": int(particle), "detections": len(rows),
                          "first_frame": first_frame, "last_frame": last_frame,
                          "observed_fraction": fraction, "median_size_px": size,
                          "median_brightness": brightness, "median_mass": float(rows.mass.median()),
                          "median_speed": median_speed,
                          "mean_speed": float(np.average(speed, weights=dt)) if len(speed) else None,   #noqa
                          "max_speed": float(speed.max()) if len(speed) else None,
                          "selected_segments": accepted, "selected": accepted > 0,
                          "rejection_reason": ";".join(reasons) if reasons else (
                              "" if accepted else "no_selected_movement")})
    annotated.loc[list(selected_indices), "selected"] = True
    for index, start in connections.items():
        annotated.at[index, "connect_from_frame"] = start

    return (annotated,
            pd.DataFrame(particles, columns=PARTICLE_COLUMNS),
            pd.DataFrame(segments, columns=SEGMENT_COLUMNS))
