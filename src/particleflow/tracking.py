"""Detect bright particles, measure appearance, and link through short dropouts."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable

import cv2
import numpy as np
import pandas as pd
import trackpy as tp

from .config import AppConfig
from .exclusion_mask import build_exclusion_mask
from .preprocessing import grayscale_frame, preprocess_frame

TRACK_COLUMNS = ["particle", "source_frame", "time_s", "x_px", "y_px", "x", "y",
                 "size_px", "mass", "signal", "brightness", "peak_brightness"]


def detect_particles(frame: np.ndarray, config: AppConfig) -> tuple[pd.DataFrame, dict]:
    """Size is Trackpy's radius of gyration; brightness is RAW aperture mean."""
    gray = preprocess_frame(frame, config.preprocessing)
    d = config.detection
    if min(gray.shape) <= d.diameter:
        raise ValueError("detection.diameter must be smaller than the image dimensions")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        features = tp.locate(gray, diameter=d.diameter, minmass=d.min_mass,
                             separation=d.separation or None)
    messages = [str(w.message) for w in caught]
    features = features.rename(columns={"size": "size_px"}).copy()
    candidates = len(features)
    features = features.loc[features["signal"] >= d.min_signal].copy()
    mask = build_exclusion_mask(frame, config.exclusion)
    if not features.empty and mask.any():
        expanded = cv2.dilate(mask.astype(np.uint8),
                             np.ones((d.diameter, d.diameter), np.uint8)).astype(bool)
        xs = np.clip(np.rint(features.x).astype(int), 0, gray.shape[1] - 1)
        ys = np.clip(np.rint(features.y).astype(int), 0, gray.shape[0] - 1)
        features = features.loc[~expanded[ys, xs]].copy()
    raw_gray = grayscale_frame(frame)
    radius = d.diameter // 2
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    aperture = xx * xx + yy * yy <= radius * radius
    brightness, peaks = [], []
    for row in features.itertuples():
        x, y = int(round(row.x)), int(round(row.y))
        left, right = max(0, x - radius), min(gray.shape[1], x + radius + 1)
        top, bottom = max(0, y - radius), min(gray.shape[0], y + radius + 1)
        local_mask = aperture[top - y + radius:bottom - y + radius,
                              left - x + radius:right - x + radius]
        pixels = raw_gray[top:bottom, left:right][local_mask]
        brightness.append(float(pixels.mean()))
        peaks.append(float(pixels.max()))
    features["brightness"] = brightness
    features["peak_brightness"] = peaks
    return features, {"candidates": candidates, "detections": len(features),
                      "warning": " | ".join(dict.fromkeys(messages))}


def track_particles(
    frames: Iterable[tuple[int, np.ndarray]], fps: float, config: AppConfig,
    preview: Callable | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Tracking requires positive finite FPS")
    chunks, diagnostics = [], []
    image_shape = None
    tp.quiet()
    for index, (source_frame, frame) in enumerate(frames):
        if image_shape is None:
            image_shape = frame.shape[:2]
        elif frame.shape[:2] != image_shape:
            raise ValueError("Video dimensions changed between frames")
        features, diagnostic = detect_particles(frame, config)
        diagnostics.append({"source_frame": source_frame, **diagnostic})
        if preview is not None and index == 0:
            preview(frame, features)
        if not features.empty:
            features["frame"] = index
            features["source_frame"] = source_frame
            chunks.append(features)
        if index % 25 == 0:
            print(f"Frame {source_frame}: {len(features)} detections", flush=True)
    report = pd.DataFrame(diagnostics, columns=["source_frame", "candidates", "detections", "warning"]) #noqa
    if not chunks:
        return pd.DataFrame(columns=TRACK_COLUMNS), report
    print("Linking detections into particle tracks...", flush=True)
    try:
        linked = tp.link_df(pd.concat(chunks, ignore_index=True),
                            search_range=config.tracking.search_range,
                            memory=config.tracking.memory,
                            pos_columns=["x", "y"])
    except tp.SubnetOversizeException as exc:
        raise ValueError("Too many ambiguous links. Reduce tracking.search_range, raise "
                         "detection.min_mass/min_signal, or increase detection.separation.") from exc   #noqa
    linked = linked.sort_values(["particle", "source_frame"]).copy()
    scale = config.calibration.mm_per_pixel or 1.0
    linked["time_s"] = linked.source_frame / fps
    linked["x_px"], linked["y_px"] = linked.x.copy(), linked.y.copy()
    linked["x"], linked["y"] = linked.x_px * scale, (image_shape[0] - linked.y_px) * scale
    return linked[TRACK_COLUMNS].reset_index(drop=True), report
