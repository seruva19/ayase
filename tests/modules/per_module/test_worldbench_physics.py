"""CPU tests for the controlled-scene WorldBench-inspired physics proxy."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from ayase.models import Sample
from ..conftest import _test_module_basics


FPS = 20
FRAME_COUNT = 30
PIXELS_PER_METER = (2 * 0.12 * FPS**2) / 9.80665


def _frame(index, missing=(), area_jumps=(), upward=False):
    frame = np.zeros((160, 128, 3), dtype=np.uint8)
    if index not in missing:
        y = round((125 if upward else 18) + (-0.12 if upward else 0.12) * index**2)
        cv2.circle(frame, (64, y), 18 if index in area_jumps else 8, (255, 255, 255), -1)
    return frame


def _video(path, missing=(), area_jumps=(), upward=False, fps=FPS):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (128, 160))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG video writer unavailable")
    try:
        for i in range(FRAME_COUNT):
            writer.write(_frame(i, missing, area_jumps, upward))
    finally:
        writer.release()
    return Sample(path=path, is_video=True)


def _module(**config):
    from ayase.modules.worldbench_physics import WorldBenchPhysicsModule

    module = WorldBenchPhysicsModule({"test_mode": True, **config})
    module.on_mount()
    return module


def test_worldbench_physics_basics():
    from ayase.modules.worldbench_physics import WorldBenchPhysicsModule

    _test_module_basics(WorldBenchPhysicsModule, "worldbench_physics")


def test_calibrated_parabola_and_uncalibrated_fit(tmp_path):
    sample = _video(tmp_path / "fall.avi")
    result = _module(pixels_per_meter=PIXELS_PER_METER).process(sample)
    assert result is sample
    assert result.quality_metrics.worldbench_gravity_r2 > 0.99
    assert result.quality_metrics.worldbench_gravity_rel_err < 0.03
    assert result.quality_metrics.worldbench_permanence_score == pytest.approx(1.0)

    uncalibrated = Sample(path=sample.path, is_video=True)
    metrics = _module().process(uncalibrated).quality_metrics
    assert metrics.worldbench_gravity_r2 > 0.99
    assert metrics.worldbench_gravity_rel_err is None
    assert metrics.worldbench_permanence_score == pytest.approx(1.0)


def test_missing_frames_preserve_time_and_reduce_permanence(tmp_path):
    missing = {7, 8, 9, 10, 11}
    sample = _video(tmp_path / "missing.avi", missing=missing)
    metrics = _module(pixels_per_meter=PIXELS_PER_METER).process(sample).quality_metrics
    assert metrics.worldbench_permanence_score == pytest.approx((FRAME_COUNT - len(missing)) / FRAME_COUNT)
    assert metrics.worldbench_gravity_r2 > 0.99
    assert metrics.worldbench_gravity_rel_err < 0.03


def test_area_jump_reduces_permanence_and_tracking_recovers(tmp_path):
    area_jumps = {12, 13, 14}
    sample = _video(tmp_path / "area.avi", area_jumps=area_jumps)
    metrics = _module().process(sample).quality_metrics
    assert metrics.worldbench_permanence_score == pytest.approx((FRAME_COUNT - len(area_jumps)) / FRAME_COUNT)
    assert metrics.worldbench_gravity_r2 > 0.99


def test_opposite_acceleration_is_not_treated_as_gravity(tmp_path):
    sample = _video(tmp_path / "upward.avi", upward=True)
    metrics = _module(pixels_per_meter=PIXELS_PER_METER).process(sample).quality_metrics
    assert metrics.worldbench_gravity_r2 > 0.99
    assert metrics.worldbench_gravity_rel_err == pytest.approx(2.0, abs=0.03)


def test_actual_video_fps_changes_acceleration_estimate(tmp_path):
    sample = _video(tmp_path / "slow.avi", fps=FPS / 2)
    scaled = _module(pixels_per_meter=PIXELS_PER_METER / 4).process(sample).quality_metrics
    assert scaled.worldbench_gravity_rel_err < 0.03

    same_pixels = Sample(path=sample.path, is_video=True)
    unscaled = _module(pixels_per_meter=PIXELS_PER_METER).process(same_pixels).quality_metrics
    assert unscaled.worldbench_gravity_rel_err == pytest.approx(0.75, abs=0.03)


@pytest.mark.parametrize("scale", [None, 0, -1, float("nan"), "bad"])
def test_invalid_calibration_only_skips_relative_error(tmp_path, scale):
    sample = _video(tmp_path / "uncalibrated.avi")
    metrics = _module(pixels_per_meter=scale).process(sample).quality_metrics
    assert metrics.worldbench_gravity_r2 > 0.99
    assert metrics.worldbench_gravity_rel_err is None
    assert metrics.worldbench_permanence_score == pytest.approx(1.0)


class _Capture:
    def __init__(self, frames, fps=FPS, fail_at=None):
        self.frames = frames
        self.fps = fps
        self.fail_at = fail_at
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        assert prop == cv2.CAP_PROP_FPS
        return self.fps

    def read(self):
        if self.index == self.fail_at:
            raise RuntimeError("decoder failure")
        if self.index == len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self):
        self.released = True


def test_missing_fps_and_malformed_frame_still_measure_visibility(monkeypatch):
    frames = [_frame(i) for i in range(12)]
    frames[6] = None
    capture = _Capture(frames, fps=0)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    sample = Sample(path=Path("mock.avi"), is_video=True)
    result = _module(pixels_per_meter=PIXELS_PER_METER).process(sample)
    assert result is sample
    assert result.quality_metrics.worldbench_permanence_score == pytest.approx(11 / 12)
    assert result.quality_metrics.worldbench_gravity_r2 is None
    assert result.quality_metrics.worldbench_gravity_rel_err is None
    assert capture.released


def test_blank_frames_and_decoder_failure_leave_metrics_unset(monkeypatch):
    blank = np.zeros((80, 80, 3), dtype=np.uint8)
    capture = _Capture([blank] * 10)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    sample = Sample(path=Path("blank.avi"), is_video=True)
    assert _module().process(sample) is sample
    assert sample.quality_metrics is None
    assert capture.released

    broken = _Capture([_frame(i) for i in range(10)], fail_at=4)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: broken)
    sample = Sample(path=Path("broken.avi"), is_video=True)
    assert _module().process(sample) is sample
    assert sample.quality_metrics is None
    assert broken.released


def test_image_is_skipped():
    sample = Sample(path=Path("image.png"), is_video=False)
    assert _module().process(sample) is sample
    assert sample.quality_metrics is None
