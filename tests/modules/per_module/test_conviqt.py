"""Tests for conviqt module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_conviqt_basics():
    from ayase.modules.conviqt import CONVIQTModule

    _test_module_basics(CONVIQTModule, "conviqt")


def test_conviqt_image(image_sample):
    from ayase.modules.conviqt import CONVIQTModule

    image_sample.quality_metrics = QualityMetrics()
    m = CONVIQTModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample


def test_conviqt_video(video_sample):
    from ayase.modules.conviqt import CONVIQTModule

    video_sample.quality_metrics = QualityMetrics()
    m = CONVIQTModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_incomplete_clip_returns_no_score(tmp_path):
    import cv2
    from ayase.models import Sample
    from ayase.modules.conviqt import CONVIQTModule

    path = tmp_path / "empty.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (64, 64))
    writer.release()
    module = CONVIQTModule()
    module._encoder = object()
    sample = Sample(path=path, is_video=True)
    assert module.process(sample) is sample
    assert sample.quality_metrics is None


def test_test_mode_skips_setup_and_missing_input(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.conviqt import CONVIQTModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = CONVIQTModule()
    module.setup()
    module.on_mount()
    sample = Sample(path=tmp_path / "missing.avi", is_video=True)
    result = module.process(sample)
    assert result is sample
    assert getattr(result.quality_metrics, "conviqt_score", None) is None
