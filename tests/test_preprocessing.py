import numpy as np
import pytest

from particleflow.config import PreprocessingConfig
from particleflow.preprocessing import preprocess_frame


def test_disabled_preprocessing_preserves_raw_intensities():
    image = np.zeros((12, 14, 3), dtype=np.uint8)
    image[4:8, 5:9] = 230
    before = image.copy()
    result = preprocess_frame(image, PreprocessingConfig(median_size=0, gaussian_sigma=0))
    assert result.dtype == np.uint8 and result.shape == image.shape[:2]
    assert result.max() == 230
    np.testing.assert_array_equal(image, before)


def test_median_rejects_isolated_noise_but_preserves_particle_core():
    image = np.zeros((20, 20), dtype=np.uint8)
    image[2, 2] = 255
    image[10:15, 10:15] = 180
    result = preprocess_frame(image, PreprocessingConfig(gaussian_sigma=0))
    assert result[2, 2] == 0
    assert result[12, 12] == 180


def test_opening_removes_uniform_background():
    image = np.full((40, 40), 80, dtype=np.uint8)
    image[16:23, 16:23] = 200
    result = preprocess_frame(image, PreprocessingConfig(
        median_size=0, gaussian_sigma=0, background_size=15))
    assert result[0, 0] == 0
    assert result[19, 19] == 120


@pytest.mark.parametrize("image", [
    np.zeros((10, 10, 4), dtype=np.uint8),
    np.zeros((10, 10), dtype=float),
])
def test_invalid_image_raises(image):
    with pytest.raises(ValueError):
        preprocess_frame(image, PreprocessingConfig())
