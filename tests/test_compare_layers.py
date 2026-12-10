import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from particleflow.compare_layers import load_layers, make_comparison


@pytest.mark.parametrize("empty", [False, True])
def test_old_saved_grids_show_empty_cells_as_zero_and_preserve_layer_means(tmp_path, empty):
    # Older saved grids use NaN for both empty and sparsely sampled cells.
    speed = np.full((2, 2), np.nan) if empty else np.array([[np.nan, np.nan], [0, 7]])
    counts = np.zeros((2, 2), dtype=int) if empty else np.array([[0, 1], [2, 2]])
    valid = counts >= 2
    expected = np.zeros((2, 2)) if empty else np.array([[0, np.nan], [0, 7]])
    summary = {
        "schema_version": 2,
        "configuration": {"calibration": {"mm_per_pixel": 0.0}},
        "source": {"width": 64, "height": 64},
        "position_unit": "px",
        "velocity_unit": "px/s",
        "mean_speed": None if empty else 4.0,
        "selected_segments": int(counts.sum()),
    }
    for layer in range(1, 6):
        folder = tmp_path / f"sample_layer_{layer}"
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        np.savez_compressed(folder / "velocity_field.npz", mean_particle_speed=speed,
                            valid=valid, sample_count=counts)

    layers = load_layers(tmp_path)
    for item in layers:
        np.testing.assert_allclose(item["speed"], expected, equal_nan=True)
        assert item["mean_speed"] == summary["mean_speed"]

    fig = make_comparison(layers, "Empty-cell convention")
    try:
        fig.canvas.draw()
        for ax in fig.axes[:5]:
            plotted = np.ma.asarray(ax.collections[0].get_array()).reshape(2, 2)
            np.testing.assert_allclose(plotted.filled(np.nan), expected[::-1], equal_nan=True)
            np.testing.assert_array_equal(np.ma.getmaskarray(plotted), np.isnan(expected[::-1]))
    finally:
        plt.close(fig)
