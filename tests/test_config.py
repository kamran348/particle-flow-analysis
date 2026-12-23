from dataclasses import replace
from pathlib import Path

import pytest

from particleflow.config import (
    AppConfig,
    DetectionConfig,
    ExclusionConfig,
    GridConfig,
    PreprocessingConfig,
    SelectionConfig,
    TrackingConfig,
    VideoConfig,
    config_from_dict,
    load_config,
)


def test_default_config_and_json_roundtrip():
    config = load_config(Path("configs/default.toml"))
    assert config.selection.direction == "all"
    assert config.video.step == 1
    assert config_from_dict(config.to_dict()) == config


@pytest.mark.parametrize("section,value", [
    ("video", VideoConfig(step=0)),
    ("video", VideoConfig(start_frame=10, stop_frame=5)),
    ("video", VideoConfig(fps_override=float("nan"))),
    ("preprocessing", PreprocessingConfig(median_size=2)),
    ("preprocessing", PreprocessingConfig(background_size=1)),
    ("detection", DetectionConfig(diameter=8)),
    ("detection", DetectionConfig(min_mass=float("inf"))),
    ("tracking", TrackingConfig(memory=-1)),
    ("tracking", TrackingConfig(search_range=0)),
    ("selection", SelectionConfig(min_track_length=1)),
    ("selection", SelectionConfig(min_observed_fraction=0)),
    ("selection", SelectionConfig(min_speed=10, max_speed=5)),
    ("selection", SelectionConfig(min_size_px=10, max_size_px=5)),
    ("selection", SelectionConfig(max_brightness=256)),
    ("selection", SelectionConfig(direction="outward")),
    ("selection", SelectionConfig(speed_mode="unknown")),
    ("selection", SelectionConfig(edge_fraction=0.5)),
    ("grid", GridConfig(min_samples=0)),
    ("exclusion", ExclusionConfig(rectangles=((1, 2, 0, 3),))),
    ("exclusion", ExclusionConfig(overlay_colors=("purple",))),
])
def test_bad_configuration_rejected(section, value):
    with pytest.raises(ValueError):
        replace(AppConfig(), **{section: value}).validate()


def test_unknown_sections_and_keys_have_actionable_error():
    with pytest.raises(ValueError, match="PTV configuration"):
        config_from_dict({"piv": {"window_size": 32}})
    with pytest.raises(ValueError, match="min_speeed"):
        config_from_dict({"selection": {"min_speeed": 5}})


def test_zero_upper_bound_disables_size_and_speed_limit():
    AppConfig(selection=SelectionConfig(min_speed=10, min_size_px=5)).validate()
