"""Tests for motion_smoothness module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_motion_smoothness_basics():
    from ayase.modules.motion_smoothness import MotionSmoothnessModule
    _test_module_basics(MotionSmoothnessModule, "motion_smoothness")

def test_motion_smoothness_video(video_sample):
    from ayase.modules.motion_smoothness import MotionSmoothnessModule
    video_sample.quality_metrics = QualityMetrics()
    m = MotionSmoothnessModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_amt_interpolation_crops_padding_before_pixel_error(video_sample, monkeypatch):
    import numpy as np
    from ayase.modules.motion_smoothness import MotionSmoothnessModule

    module = MotionSmoothnessModule()
    assert module.config["backend"] == "amt"
    frames = [np.full((15, 17, 3), v, np.uint8) for v in (10, 40, 70)]
    monkeypatch.setattr(module, "_load_frames", lambda _: frames)
    module._device = "cpu"
    module._backend = "amt"

    def interpolate(left, right, time, scale_factor, eval):
        assert left.shape == (1, 3, 16, 32)
        assert time.item() == 0.5
        return {"imgt_pred": (left + right) / 2}

    module._amt = interpolate
    module.process(video_sample)
    assert video_sample.quality_metrics.motion_smoothness == 1.0
