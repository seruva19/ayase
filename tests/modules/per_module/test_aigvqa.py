"""Tests for aigvqa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_aigvqa_basics():
    from ayase.modules.aigvqa import AIGVQAModule
    _test_module_basics(AIGVQAModule, "aigvqa")

def test_aigvqa_image(image_sample):
    from ayase.modules.aigvqa import AIGVQAModule
    image_sample.quality_metrics = QualityMetrics()
    m = AIGVQAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_aigvqa_video(video_sample):
    from ayase.modules.aigvqa import AIGVQAModule
    video_sample.quality_metrics = QualityMetrics()
    m = AIGVQAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_aigvqa_uses_caption_and_native_score(video_sample, monkeypatch):
    from ayase.models import CaptionMetadata
    from ayase.modules import aigvqa

    module = aigvqa.AIGVQAModule()
    module._regressor = (None, None)
    video_sample.caption = None
    assert module.process(video_sample).quality_metrics is None
    video_sample.caption = CaptionMetadata(text="A green cube", length=12)

    def predict(model, tokenizer, path, caption, subsample):
        assert caption == "A green cube"
        assert subsample == 8
        return 0.63

    monkeypatch.setattr(aigvqa, "_predict", predict)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.aigvqa_score == 0.63


def test_aigvqa_fragment_shape_and_temporal_order():
    import numpy as np
    import pytest
    pytest.importorskip("torch")

    from ayase.modules.aigvqa import _fragments

    frames = [np.full((116, 128, 3), value, dtype=np.uint8) for value in (0, 100, 200)]
    fragments = _fragments(frames)
    assert fragments.shape == (4, 3, 8, 224, 224)
    assert fragments[0, 0, 0, 0, 0] < fragments[-1, 0, -1, 0, 0]
