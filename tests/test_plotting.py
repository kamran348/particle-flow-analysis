import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from particleflow.config import DetectionConfig
from particleflow.plotting import save_plots
from particleflow.ptv import VelocityField
from particleflow.tracking_video import iter_tracking_overlays


def test_plots_show_supported_field(tmp_path):
    x, y = np.meshgrid(np.arange(4.0) + 0.5, np.arange(3.0, -1.0, -1.0) + 0.5)
    u, v = np.full_like(x, 2), np.zeros_like(x)
    field = VelocityField(x, y, u, v, u.copy(), np.ones_like(x), np.ones_like(x),
                          np.ones_like(x, bool), "mm", "mm/s")
    result = save_plots(field, tmp_path, "sample.avi")
    assert result["streamlines_drawn"]
    for name in ("speed_map.png", "velocity_vectors.png", "streamlines.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_empty_and_single_cell_fields_make_explanatory_plots(tmp_path):
    for n in (1, 3):
        x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n - 1, -1, -1) + 0.5)
        missing = np.full(x.shape, np.nan)
        field = VelocityField(x, y, missing, missing, missing, np.zeros_like(x), np.zeros_like(x),
                              np.zeros_like(x, bool), "px", "px/s")
        assert not save_plots(field, tmp_path)["streamlines_drawn"]


def test_empty_speed_maps_render_zero_cells_without_inventing_vectors(tmp_path, monkeypatch):
    captured = []
    original = Axes.pcolormesh

    def inspect_mesh(ax, *args, **kwargs):
        if ax.get_title().startswith("Mean particle speed"):
            captured.append(np.ma.asarray(args[2]).copy())
        return original(ax, *args, **kwargs)

    monkeypatch.setattr(Axes, "pcolormesh", inspect_mesh)
    for n in (1, 3):
        x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n - 1, -1, -1) + 0.5)
        missing = np.full(x.shape, np.nan)
        zeros = np.zeros_like(x)
        field = VelocityField(x, y, missing, missing, zeros, zeros, zeros,
                              np.zeros_like(x, bool), "px", "px/s")
        assert not save_plots(field, tmp_path)["streamlines_drawn"]

    assert len(captured) == 2
    for values in captured:
        assert not np.ma.getmaskarray(values).any()
        assert (values == 0).all()


def test_replay_does_not_connect_rejected_movements():
    raw = np.zeros((96, 128, 3), dtype=np.uint8)
    tracks = pd.DataFrame({
        "particle": [0] * 4, "source_frame": [0, 1, 2, 3],
        "x": [20, 40, 60, 80], "y": [-60] * 4,
        "selected": [True] * 4, "connect_from_frame": [-1, 0, -1, 2],
    })
    overlays = list(iter_tracking_overlays([(i, raw) for i in range(4)],
                                          tracks, 10, DetectionConfig(), trail_length=4))
    assert overlays[1][1][60, 30].any()
    assert not overlays[2][1][60, 50].any()
    assert overlays[3][1][60, 70].any()
    assert not raw.any()


def test_single_supported_cell_fills_its_physical_extent_and_zero_vectors_are_safe(tmp_path, monkeypatch):  #noqa
    captured = []
    original = Axes.pcolormesh

    def inspect_mesh(ax, *args, **kwargs):
        result = original(ax, *args, **kwargs)
        if len(args) == 3 and np.shape(args[2]) == (1, 1):
            captured.append(result.get_coordinates())
        return result

    monkeypatch.setattr(Axes, "pcolormesh", inspect_mesh)
    zero = np.zeros((1, 1))
    field = VelocityField(np.array([[64.0]]), np.array([[48.0]]), zero, zero,
                          np.array([[10.0]]), np.array([[2]]), np.array([[0.2]]),
                          np.array([[True]]), "px", "px/s")
    assert not save_plots(field, tmp_path)["streamlines_drawn"]
    assert len(captured) == 1
    np.testing.assert_allclose(captured[0][0, 0], [0, 0])
    np.testing.assert_allclose(captured[0][-1, -1], [128, 96])


def test_replay_does_not_draw_through_missing_frames_and_undoes_calibration():
    raw = np.zeros((96, 128, 3), dtype=np.uint8)
    tracks = pd.DataFrame({
        "particle": [0, 0], "source_frame": [0, 2], "x": [2, 6], "y": [-6, -6],
        "selected": [True, True], "connect_from_frame": [-1, 0],
    })
    overlays = list(iter_tracking_overlays([(i, raw) for i in range(3)], tracks, 10,
                                          DetectionConfig(), mm_per_pixel=0.1))
    assert not overlays[1][1][53:68, 13:28].any()
    assert not overlays[2][1][60, 40].any()
    assert overlays[2][1][53:68, 53:68].any()
