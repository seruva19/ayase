"""Tests for deepdc module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_deepdc_basics():
    from ayase.modules.deepdc import DeepDCModule
    _test_module_basics(DeepDCModule, "deepdc")

def test_deepdc_image(image_sample):
    from ayase.modules.deepdc import DeepDCModule
    image_sample.quality_metrics = QualityMetrics()
    m = DeepDCModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_deepdc_video(video_sample):
    from ayase.modules.deepdc import DeepDCModule
    video_sample.quality_metrics = QualityMetrics()
    m = DeepDCModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample

def test_deepdc_requires_reference_and_passes_both_inputs(image_sample, monkeypatch):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    from ayase.modules import deepdc

    distorted = np.zeros((2, 2, 3), dtype=np.uint8)
    reference = np.ones_like(distorted)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    decode = Mock(side_effect=[reference, distorted])
    monkeypatch.setattr(deepdc, "load_representative_frame", decode)
    module = deepdc.DeepDCModule()
    module._ml_available = True
    module._model = Mock(return_value=0.25)
    distorted_tensor = SimpleNamespace(shape=(1, 3, 2, 2))
    reference_tensor = SimpleNamespace(shape=(1, 3, 2, 2))
    monkeypatch.setattr(
        module, "_as_tensor", lambda frame: reference_tensor if frame is reference else distorted_tensor
    )

    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    decode.assert_not_called()

    image_sample.reference_path = image_sample.path.with_name("reference.png")
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.deepdc_score == 0.25
    module._model.assert_called_once_with(distorted_tensor, reference_tensor)
    assert module._model.call_args.args[0] is distorted_tensor
    assert module._model.call_args.args[1] is reference_tensor
