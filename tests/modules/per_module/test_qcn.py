"""Tests for qcn module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_qcn_basics():
    from ayase.modules.qcn import QCNModule
    _test_module_basics(QCNModule, "qcn")

def test_qcn_image(image_sample):
    from ayase.modules.qcn import QCNModule
    image_sample.quality_metrics = QualityMetrics()
    m = QCNModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_qcn_video(video_sample):
    from ayase.modules.qcn import QCNModule
    video_sample.quality_metrics = QualityMetrics()
    m = QCNModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_projection_uses_adjacent_pivots():
    import pytest
    import torch

    from ayase.modules.qcn import _project_score

    feature = torch.tensor([3., 0.])
    pivots = torch.tensor([[0., 0.], [2., 0.], [4., 0.]])
    assert _project_score(feature, pivots, torch.tensor([0., 20., 80.])) == pytest.approx(50.0)


def test_frame_aggregation_and_empty_input(monkeypatch, video_sample):
    from ayase.modules import qcn

    module = qcn.QCNModule()
    module._metric = object()
    monkeypatch.setattr(module, "_score", float)
    monkeypatch.setattr(qcn, "sample_frames", lambda *args, **kwargs: [])
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
    monkeypatch.setattr(qcn, "sample_frames", lambda *args, **kwargs: [18, 62])
    assert module.process(video_sample).quality_metrics.qcn_score == 40


def test_test_mode_skips_qcn_assets(monkeypatch):
    from ayase.modules import qcn

    def unexpected(*args, **kwargs):
        raise AssertionError("test mode attempted a download")

    monkeypatch.setattr(qcn, "download_model_file", unexpected)
    qcn.QCNModule({"test_mode": True}).setup()
