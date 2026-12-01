"""Tests for kvq module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_kvq_basics():
    from ayase.modules.kvq import KVQModule
    _test_module_basics(KVQModule, "kvq")

def test_kvq_image(image_sample):
    from ayase.modules.kvq import KVQModule
    image_sample.quality_metrics = QualityMetrics()
    m = KVQModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_kvq_video(video_sample):
    from ayase.modules.kvq import KVQModule
    video_sample.quality_metrics = QualityMetrics()
    m = KVQModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample

def test_kvq_uses_native_weighted_and_local_scores(video_sample, monkeypatch):
    from ayase.modules import kvq

    module = kvq.KVQModule()
    module._model = object()
    monkeypatch.setattr(kvq, "sample_frames", lambda *args, **kwargs: [object()])
    monkeypatch.setattr(kvq, "_predict", lambda *args: (3.25, 2.50))
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.kvq_score == 3.25
    assert video_sample.quality_metrics.kvq_unweighted_score == 2.50


def test_kvq_rejects_modified_artifact(tmp_path):
    import pytest

    from ayase.modules.kvq import _verify

    path = tmp_path / "weights.pth"
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _verify(path, "0" * 64)
