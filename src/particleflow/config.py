"""Validated configuration for particle detection, tracking and selection."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class VideoConfig:
    path: Path = Path("data/raw/particles.avi")
    start_frame: int = 0
    stop_frame: int = 0
    step: int = 1
    fps_override: float = 0.0


@dataclass(frozen=True)
class PreprocessingConfig:
    median_size: int = 3
    gaussian_sigma: float = 0.7
    background_size: int = 0
    clahe_clip_limit: float = 0.0


@dataclass(frozen=True)
class DetectionConfig:
    diameter: int = 15
    min_mass: float = 100.0
    min_signal: float = 0.0
    separation: float = 0.0


@dataclass(frozen=True)
class TrackingConfig:
    search_range: float = 7.0
    memory: int = 3


@dataclass(frozen=True)
class SelectionConfig:
    min_track_length: int = 5
    min_observed_fraction: float = 0.5
    min_size_px: float = 0.0
    max_size_px: float = 0.0
    min_brightness: float = 0.0
    max_brightness: float = 255.0
    min_speed: float = 0.0
    max_speed: float = 0.0
    speed_mode: str = "segment"
    direction: str = "all"
    edge_fraction: float = 0.0


@dataclass(frozen=True)
class GridConfig:
    cell_size_px: int = 128
    min_samples: int = 2


@dataclass(frozen=True)
class CalibrationConfig:
    mm_per_pixel: float = 0.0


@dataclass(frozen=True)
class ExclusionConfig:
    rectangles: tuple[tuple[int, int, int, int], ...] = ()
    overlay_colors: tuple[str, ...] = ()
    padding: int = 60


@dataclass(frozen=True)
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    exclusion: ExclusionConfig = field(default_factory=ExclusionConfig)

    def validate(self) -> None:
        def integer(name, value, minimum=0):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        def number(name, value, minimum=0.0):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number >= {minimum}")
            if not isfinite(value) or value < minimum:
                raise ValueError(f"{name} must be a finite number >= {minimum}")

        v, p, d, t, s, g = (self.video, self.preprocessing, self.detection,
                            self.tracking, self.selection, self.grid)
        integer("video.start_frame", v.start_frame)
        integer("video.stop_frame", v.stop_frame)
        integer("video.step", v.step, 1)
        number("video.fps_override", v.fps_override)
        if v.stop_frame and v.stop_frame <= v.start_frame:
            raise ValueError("video.stop_frame must exceed start_frame (or be 0)")
        number("calibration.mm_per_pixel", self.calibration.mm_per_pixel)
        for name in ("median_size", "background_size"):
            value = getattr(p, name)
            integer(f"preprocessing.{name}", value)
            if value and (value < 3 or value % 2 == 0):
                raise ValueError(f"preprocessing.{name} must be 0 or an odd integer >= 3")
        number("preprocessing.gaussian_sigma", p.gaussian_sigma)
        number("preprocessing.clahe_clip_limit", p.clahe_clip_limit)
        integer("detection.diameter", d.diameter, 3)
        if d.diameter % 2 == 0:
            raise ValueError("detection.diameter must be odd")
        for name in ("min_mass", "min_signal", "separation"):
            number(f"detection.{name}", getattr(d, name))
        number("tracking.search_range", t.search_range)
        if t.search_range == 0:
            raise ValueError("tracking.search_range must be positive")
        integer("tracking.memory", t.memory)
        integer("selection.min_track_length", s.min_track_length, 2)
        for name in ("min_observed_fraction", "min_size_px", "max_size_px",
                     "min_brightness", "max_brightness", "min_speed", "max_speed",
                     "edge_fraction"):
            number(f"selection.{name}", getattr(s, name))
        if not 0 < s.min_observed_fraction <= 1:
            raise ValueError("selection.min_observed_fraction must be in (0, 1]")
        for low, high in ((s.min_size_px, s.max_size_px), (s.min_speed, s.max_speed)):
            if high and high < low:
                raise ValueError("selection maximum must be >= minimum (or 0 to disable)")
        if not s.min_brightness <= s.max_brightness <= 255:
            raise ValueError("selection brightness bounds must satisfy 0 <= min <= max <= 255")
        if s.speed_mode not in ("segment", "track_median"):
            raise ValueError("selection.speed_mode must be 'segment' or 'track_median'")
        if s.direction not in ("all", "inward"):
            raise ValueError("selection.direction must be 'all' or 'inward'")
        if not 0 <= s.edge_fraction < 0.5:
            raise ValueError("selection.edge_fraction must be in [0, 0.5)")
        integer("grid.cell_size_px", g.cell_size_px, 1)
        integer("grid.min_samples", g.min_samples, 1)
        integer("exclusion.padding", self.exclusion.padding)
        if any(c not in ("red", "green") for c in self.exclusion.overlay_colors):
            raise ValueError("exclusion.overlay_colors supports only 'red' and 'green'")
        for rect in self.exclusion.rectangles:
            if (len(rect) != 4 or any(type(x) is not int for x in rect)
                    or not 0 <= rect[0] < rect[2] or not 0 <= rect[1] < rect[3]):
                raise ValueError("exclusion.rectangles needs integer [left, top, right, bottom]")

    def to_dict(self) -> dict:
        result = asdict(self)
        result["video"]["path"] = str(self.video.path)
        result["exclusion"]["overlay_colors"] = list(self.exclusion.overlay_colors)
        result["exclusion"]["rectangles"] = [list(rect) for rect in self.exclusion.rectangles]
        return result


def config_from_dict(raw: dict) -> AppConfig:
    sections = {
        "video": VideoConfig, "preprocessing": PreprocessingConfig,
        "detection": DetectionConfig, "tracking": TrackingConfig,
        "selection": SelectionConfig, "grid": GridConfig,
        "calibration": CalibrationConfig, "exclusion": ExclusionConfig,
    }
    extras = set(raw) - sections.keys()
    if extras:
        raise ValueError(f"Unknown config sections: {sorted(extras)}."
                         "See configs/default.toml for the PTV configuration.")
    values = {}
    for name, cls in sections.items():
        section = dict(raw.get(name, {}))
        unknown = set(section) - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"Unknown {name} settings: {sorted(unknown)}")
        if name == "video" and "path" in section:
            section["path"] = Path(section["path"])
        if name == "exclusion":
            if "overlay_colors" in section:
                section["overlay_colors"] = tuple(section["overlay_colors"])
            if "rectangles" in section:
                section["rectangles"] = tuple(tuple(rect) for rect in section["rectangles"])
        values[name] = cls(**section)
    config = AppConfig(**values)
    config.validate()
    return config


def load_config(path: str | Path) -> AppConfig:
    """Paths in TOML remain relative to the project working directory."""
    with Path(path).open("rb") as handle:
        return config_from_dict(tomllib.load(handle))
