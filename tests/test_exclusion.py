import numpy as np
import pytest

from particleflow.config import AppConfig, DetectionConfig, ExclusionConfig, PreprocessingConfig
from particleflow.exclusion_mask import build_exclusion_mask
from particleflow.tracking import detect_particles


def test_color_mask_follows_overlay_and_covers_nearby_label():
    frame = np.full((100, 100, 3), 120, dtype=np.uint8)
    frame[20, 20] = (0, 0, 255)
    frame[70, 70] = (0, 255, 0)
    config = ExclusionConfig(overlay_colors=("red",), padding=5)
    before = build_exclusion_mask(frame, config)
    assert before[21:24, 21:24].all()
    assert not before[70, 70]
    frame[20, 20] = 120
    frame[50, 50] = (0, 0, 255)
    after = build_exclusion_mask(frame, config)
    assert after[50, 50] and not after[20, 20]
    both = build_exclusion_mask(frame, ExclusionConfig(overlay_colors=("red", "green"), padding=0))
    assert both[50, 50] and both[70, 70]


def test_fixed_rectangles_and_disabled_mask():
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    assert not build_exclusion_mask(frame, ExclusionConfig()).any()
    mask = build_exclusion_mask(frame, ExclusionConfig(rectangles=((2, 3, 5, 7),)))
    assert mask.sum() == 12 and mask[3:7, 2:5].all()
    with pytest.raises(ValueError, match="outside"):
        build_exclusion_mask(frame, ExclusionConfig(rectangles=((2, 3, 25, 7),)))


def test_exclusion_removes_detections_whose_apertures_touch_mask():
    yy, xx = np.mgrid[:96, :96]
    image = 220 * np.exp(-((xx - 30) ** 2 + (yy - 40) ** 2) / 8)
    image += 220 * np.exp(-((xx - 70) ** 2 + (yy - 70) ** 2) / 8)
    image = np.repeat(image.astype(np.uint8)[:, :, None], 3, axis=2)
    config = AppConfig(
        preprocessing=PreprocessingConfig(median_size=0),
        detection=DetectionConfig(diameter=11, min_mass=10),
        exclusion=ExclusionConfig(rectangles=((33, 39, 35, 42),)),
    )
    features, _ = detect_particles(image, config)
    assert len(features) == 1
    assert features.iloc[0].x == pytest.approx(70, abs=0.2)
