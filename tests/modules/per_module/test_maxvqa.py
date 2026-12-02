"""Tests for maxvqa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_maxvqa_basics():
    from ayase.modules.maxvqa import MaxVQAModule
    _test_module_basics(MaxVQAModule, "maxvqa")

def test_maxvqa_image(image_sample):
    from ayase.modules.maxvqa import MaxVQAModule
    image_sample.quality_metrics = QualityMetrics()
    m = MaxVQAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_maxvqa_video(video_sample):
    from ayase.modules.maxvqa import MaxVQAModule
    video_sample.quality_metrics = QualityMetrics()
    m = MaxVQAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_maxvqa_test_mode_does_not_load_models(monkeypatch):
    from ayase.modules.maxvqa import MaxVQAModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = MaxVQAModule()
    monkeypatch.setattr(module, "_setup_models", lambda: (_ for _ in ()).throw(AssertionError()))
    module.setup()
    assert not module._ml_available


def test_maxvqa_prompt_pair_probability_matches_reference():
    import torch
    from ayase.modules.maxvqa import _make_head

    torch.manual_seed(41)
    head = _make_head().eval()
    features = torch.randn(1, 2, 3, 1792)
    text = torch.randn(32, 1024)
    with torch.inference_mode():
        actual = head(features, text)
        visual = head.implicit_mlp(features)[..., :1024] + features[..., :1024]
        reference = torch.sigmoid(2 * (visual @ (text[:16] - text[16:]).T)).mean((1, 2))
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)


def test_maxvqa_populates_overall_and_axes(video_sample, monkeypatch):
    from ayase.modules.maxvqa import MaxVQAModule, _POSITIVE

    module = MaxVQAModule()
    module._ml_available = True
    monkeypatch.setattr(module, "_predict", lambda path: [index / 20 for index in range(16)])
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.maxvqa_score == 0.0
    assert video_sample.metadata["maxvqa_axes"] == {
        axis: index / 20 for index, axis in enumerate(_POSITIVE)
    }


def test_maxvqa_rejects_invalid_scores(video_sample, monkeypatch):
    from ayase.modules.maxvqa import MaxVQAModule

    module = MaxVQAModule()
    module._ml_available = True
    monkeypatch.setattr(module, "_predict", lambda path: [float("nan")] * 16)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
    assert "maxvqa_axes" not in video_sample.metadata


def test_maxvqa_skips_images_and_decode_failures(image_sample, video_sample, monkeypatch):
    from ayase.modules.maxvqa import MaxVQAModule

    module = MaxVQAModule()
    module._ml_available = True
    calls = []

    def fail(path):
        calls.append(path)
        raise ValueError("invalid video")

    monkeypatch.setattr(module, "_predict", fail)
    assert module.process(image_sample) is image_sample
    assert calls == []
    assert module.process(video_sample) is video_sample
    assert calls == [video_sample.path]
    assert video_sample.quality_metrics is None
