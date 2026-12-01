"""Noise reduction for detection; raw intensities are measured separately."""

from __future__ import annotations

import cv2
import numpy as np

from .config import PreprocessingConfig


def grayscale_frame(frame: np.ndarray) -> np.ndarray:
    if frame.dtype != np.uint8:
        raise ValueError("Expected uint8 video frame")
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.ndim == 2:
        return frame.copy()
    raise ValueError("Expected BGR image (H,W,3) or grayscale (H,W)")


def preprocess_frame(frame: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    gray = grayscale_frame(frame)
    if config.median_size:
        gray = cv2.medianBlur(gray, config.median_size)
    if config.gaussian_sigma:
        gray = cv2.GaussianBlur(gray, (0, 0), config.gaussian_sigma)
    if config.background_size:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (config.background_size,) * 2)
        gray = cv2.subtract(gray, cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel))
    if config.clahe_clip_limit:
        clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    return gray
