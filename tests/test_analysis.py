import numpy as np
import pandas as pd
import pytest

from particleflow.analysis import summarize_field
from particleflow.config import GridConfig
from particleflow.ptv import grid_segments
from particleflow.selection import SEGMENT_COLUMNS


def test_opposing_velocities_cancel_vectors_but_not_speed():
    segments = pd.DataFrame([
        {"x_px": 10, "y_px": 10, "vx": 10, "vy": 0, "speed": 10, "dt_s": 0.1, "selected": True},
        {"x_px": 10, "y_px": 10, "vx": -10, "vy": 0, "speed": 10, "dt_s": 0.1, "selected": True},
    ])
    field = grid_segments(segments, (64, 64), GridConfig(cell_size_px=32))
    assert field.valid.sum() == 1
    assert field.u[0, 0] == 0
    assert field.mean_speed[0, 0] == 10
    summary = summarize_field(field, segments)
    assert summary["mean_speed"] == 10
    assert summary["mean_u"] == 0


def test_time_weighting_handles_gaps_and_excludes_rejected_segments():
    segments = pd.DataFrame([
        {"x_px": 10, "y_px": 10, "vx": 10, "vy": 0, "speed": 10, "dt_s": 0.1, "selected": True},
        {"x_px": 10, "y_px": 10, "vx": 20, "vy": 0, "speed": 20, "dt_s": 0.3, "selected": True},
        {"x_px": 10, "y_px": 10, "vx": 999, "vy": 0, "speed": 999, "dt_s": 1.0, "selected": False},
    ])
    field = grid_segments(segments, (64, 64), GridConfig(cell_size_px=32))
    assert field.u[0, 0] == pytest.approx(17.5)
    assert field.duration_s[0, 0] == pytest.approx(0.4)
    assert field.sample_count[0, 0] == 2
    assert summarize_field(field, segments)["mean_speed"] == pytest.approx(17.5)


def test_grid_covers_image_borders_and_scales_positions():
    segments = pd.DataFrame([
        {"x_px": 99, "y_px": 69, "vx": 2, "vy": 1, "speed": np.sqrt(5), "dt_s": 1, "selected": True},
    ])
    field = grid_segments(segments, (70, 100), GridConfig(cell_size_px=32, min_samples=1), 0.1)
    assert field.u.shape == (3, 4)
    assert field.valid[-1, -1]
    assert field.x[0, 0] == pytest.approx(1.25)
    assert field.position_unit == "mm" and field.velocity_unit == "mm/s"
    assert np.isnan(field.u[0, 0])


def test_empty_field_reports_null_statistics_and_missing_cells():
    segments = pd.DataFrame(columns=SEGMENT_COLUMNS)
    field = grid_segments(segments, (64, 64), GridConfig())
    summary = summarize_field(field, segments)
    assert summary["mean_speed"] is None
    assert summary["max_speed"] is None
    assert summary["valid_vector_fraction"] == 0
    assert np.isnan(field.u).all()
    assert np.isnan(field.v).all()
    assert not field.valid.any()
    assert (field.sample_count == 0).all()
    assert (field.mean_speed == 0).all()


def test_empty_sparse_and_supported_cells_keep_distinct_speed_meanings():
    segments = pd.DataFrame([
        {"x_px": 10, "y_px": 10, "vx": 3, "vy": 4, "speed": 5, "dt_s": 1, "selected": True},
        {"x_px": 10, "y_px": 10, "vx": 3, "vy": 4, "speed": 5, "dt_s": 1, "selected": True},
        {"x_px": 42, "y_px": 10, "vx": 0, "vy": 6, "speed": 6, "dt_s": 1, "selected": True},
    ])
    field = grid_segments(segments, (64, 64), GridConfig(cell_size_px=32, min_samples=2))

    np.testing.assert_array_equal(field.sample_count, [[2, 1], [0, 0]])
    np.testing.assert_array_equal(field.valid, [[True, False], [False, False]])
    np.testing.assert_allclose(field.mean_speed, [[5, np.nan], [0, 0]], equal_nan=True)
    assert np.isnan(field.u[~field.valid]).all()
    assert np.isnan(field.v[~field.valid]).all()
    # Neither the empty-cell zeros nor the grid support threshold alter global means.
    assert summarize_field(field, segments)["mean_speed"] == pytest.approx(16 / 3)
