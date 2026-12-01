from dataclasses import replace

import cv2
import pytest

from particleflow.config import VideoConfig
from particleflow.synthetic import create_demo_video
from particleflow.video import get_video_info, iter_frames


@pytest.mark.parametrize("suffix,codec", [(".avi", "MJPG"), (".mp4", "mp4v"), (".wmv", "WMV2")])
def test_supported_containers_decode_and_keep_source_frame_indices(write_video, suffix, codec):
    path = write_video("input" + suffix, codec)
    config = VideoConfig(path=path, start_frame=2, stop_frame=10, step=3)
    info = get_video_info(config)
    assert info.fps == pytest.approx(10, rel=0.01)
    assert info.width == 128 and info.height == 96
    frames = list(iter_frames(config))
    assert [index for index, _ in frames] == [2, 5, 8]
    assert all(image.shape == (96, 128, 3) for _, image in frames)
    assert get_video_info(replace(config, fps_override=20)).fps == 20


def test_demo_video_streams_frames(tmp_path):
    path = create_demo_video(tmp_path / "demo.avi", width=96, height=96,
                             n_frames=5, n_particles=12)
    settings = VideoConfig(path=path, step=2)
    assert get_video_info(settings).fps > 0
    assert [index for index, _ in iter_frames(settings)] == [0, 2, 4]


def test_missing_corrupt_and_unsupported_inputs_have_explicit_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        get_video_info(VideoConfig(path=tmp_path / "missing.avi"))
    corrupt = tmp_path / "corrupt.avi"
    corrupt.write_bytes(b"not a video")
    with pytest.raises(OSError, match="decode"):
        get_video_info(VideoConfig(path=corrupt))
    unsupported = tmp_path / "input.mov"
    unsupported.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="AVI, MP4 and WMV"):
        get_video_info(VideoConfig(path=unsupported))
