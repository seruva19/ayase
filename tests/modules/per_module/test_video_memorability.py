"""Tests for video_memorability module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_video_memorability_basics():
    from ayase.modules.video_memorability import VideoMemorabilityModule
    _test_module_basics(VideoMemorabilityModule, "video_memorability")

def test_video_memorability_image(image_sample):
    from ayase.modules.video_memorability import VideoMemorabilityModule
    image_sample.quality_metrics = QualityMetrics()
    m = VideoMemorabilityModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_video_memorability_video(video_sample):
    from ayase.modules.video_memorability import VideoMemorabilityModule
    video_sample.quality_metrics = QualityMetrics()
    m = VideoMemorabilityModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_uniform_frame_mean(monkeypatch, video_sample):
    import numpy as np
    import torch
    from ayase.modules import video_memorability

    module = video_memorability.VideoMemorabilityModule()
    module._ml_available = True
    module._device = "cpu"
    module._transform = lambda frame: torch.tensor(float(np.asarray(frame).mean()) / 255)
    module._model = lambda batch: batch
    monkeypatch.setattr(video_memorability, "sample_frames", lambda *a, **kw: [
        np.full((4, 4, 3), value, dtype=np.uint8) for value in (0, 255)])
    assert module.process(video_sample).quality_metrics.video_memorability == .5
