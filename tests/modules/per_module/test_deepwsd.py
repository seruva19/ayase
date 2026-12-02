"""Tests for deepwsd module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_deepwsd_basics():
    from ayase.modules.deepwsd import DeepWSDModule

    _test_module_basics(DeepWSDModule, "deepwsd")


def test_deepwsd_image(image_sample):
    from ayase.modules.deepwsd import DeepWSDModule

    image_sample.quality_metrics = QualityMetrics()
    m = DeepWSDModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample


def test_deepwsd_video(video_sample):
    from ayase.modules.deepwsd import DeepWSDModule

    video_sample.quality_metrics = QualityMetrics()
    m = DeepWSDModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_frame_pair_distance(image_sample):
    import torch
    from ayase.modules.deepwsd import DeepWSDModule

    module = DeepWSDModule()
    module._device = "cpu"
    module._ml_available = True
    module._model = lambda x, y, as_loss: torch.abs(x - y).mean()
    image_sample.reference_path = image_sample.path
    assert module.process(image_sample).quality_metrics.deepwsd_score == 0.0
    image_sample.reference_path = None
    image_sample.quality_metrics = None
    assert module.process(image_sample).quality_metrics.deepwsd_score is None


def test_test_mode_skips_setup_and_missing_input(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.deepwsd import DeepWSDModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = DeepWSDModule()
    module.setup()
    module.on_mount()
    sample = Sample(path=tmp_path / "missing.avi", is_video=True)
    result = module.process(sample)
    assert result is sample
    assert getattr(result.quality_metrics, "deepwsd_score", None) is None
