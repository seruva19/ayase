"""Tests for aigv_assessor module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_aigv_assessor_basics():
    from ayase.modules.aigv_assessor import AIGVAssessorModule
    _test_module_basics(AIGVAssessorModule, "aigv_assessor")

def test_aigv_assessor_video(video_sample):
    from ayase.modules.aigv_assessor import AIGVAssessorModule
    video_sample.quality_metrics = QualityMetrics()
    m = AIGVAssessorModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample

def test_aigv_native_regression_and_caption(video_sample, monkeypatch):
    from ayase.models import CaptionMetadata
    from ayase.modules import aigv_assessor

    module = aigv_assessor.AIGVAssessorModule()
    module._regressors = {"static": (None, None), "alignment": (None, None)}
    calls = []

    def predict(model, tokenizer, path, subsample, prompt, answer):
        calls.append(prompt)
        return 62.5

    monkeypatch.setattr(aigv_assessor, "predict_regression", predict)
    video_sample.caption = None
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.aigv_static_est == 62.5
    assert video_sample.quality_metrics.aigv_alignment_est is None
    video_sample.caption = CaptionMetadata(text="A green cube", length=12)
    module.process(video_sample)
    assert video_sample.quality_metrics.aigv_alignment_est == 62.5
    assert calls[-1].endswith("prompt: A green cube")
