"""Tests for afine module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_afine_basics():
    from ayase.modules.afine import AFINEModule
    _test_module_basics(AFINEModule, "afine")

def test_afine_image(image_sample):
    from ayase.modules.afine import AFINEModule
    image_sample.quality_metrics = QualityMetrics()
    m = AFINEModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_afine_video(video_sample):
    from ayase.modules.afine import AFINEModule
    video_sample.quality_metrics = QualityMetrics()
    m = AFINEModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample

def test_afine_auto_selects_model(image_sample, monkeypatch):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock, sentinel

    import numpy as np
    from ayase.modules.afine import AFINEModule

    nr_model = Mock(return_value=SimpleNamespace(item=lambda: 0.4))
    fr_model = Mock(return_value=SimpleNamespace(item=lambda: 0.2))
    factory = Mock(side_effect=[nr_model, fr_model])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(
        IMREAD_COLOR=1, imread=lambda *args: np.zeros((2, 2, 3), dtype=np.uint8)
    ))
    module = AFINEModule()
    module._create_metric = factory
    monkeypatch.setattr(module, "_load_frames", lambda sample: [sentinel.frame])
    tensor = SimpleNamespace(shape=(1, 3, 2, 2))
    monkeypatch.setattr(module, "_as_tensor", lambda frame: tensor)

    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.afine_score == 0.4
    factory.assert_called_with("afine_nr", device="cpu")
    nr_model.assert_called_once_with(tensor)

    image_sample.reference_path = image_sample.path
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.afine_score == 0.2
    factory.assert_called_with("afine_fr", device="cpu")
    fr_model.assert_called_once_with(tensor, tensor)


def test_afine_unavailable_weights(image_sample, monkeypatch):
    from unittest.mock import Mock, sentinel
    from ayase.modules.afine import AFINEModule

    module = AFINEModule()
    module._create_metric = Mock(side_effect=FileNotFoundError("weights"))
    monkeypatch.setattr(module, "_load_frames", lambda sample: [sentinel.frame])
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
