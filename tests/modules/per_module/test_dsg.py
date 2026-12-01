"""Tests for dsg module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_dsg_basics():
    from ayase.modules.dsg import DSGModule
    _test_module_basics(DSGModule, "dsg")

def test_dsg_image(image_sample):
    from ayase.modules.dsg import DSGModule
    image_sample.quality_metrics = QualityMetrics()
    m = DSGModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_dsg_video(video_sample):
    from ayase.modules.dsg import DSGModule
    video_sample.quality_metrics = QualityMetrics()
    m = DSGModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample

def test_dsg_dependency_failure_is_transitive(image_sample, monkeypatch):
    from ayase.modules.dsg import DSGModule

    image_sample.quality_metrics = QualityMetrics(auto_caption="A red dog in a field")
    module = DSGModule()
    module._model = object()
    outputs = iter(['[{"id": 3, "question": "Red?", "parents": [2]},'
                    '{"id": 2, "question": "In a field?", "parents": [1]},'
                    '{"id": 1, "question": "Dog?", "parents": []}]', "No.", "Yes", "Yes"])
    monkeypatch.setattr(module, "_generate", lambda *args: next(outputs))
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.dsg_score == 0
    assert image_sample.quality_metrics.dsg_raw_score == 2 / 3


def test_dsg_video_averages_per_frame(video_sample, monkeypatch):
    import numpy as np

    from ayase.modules import dsg

    video_sample.quality_metrics = QualityMetrics(auto_caption="A dog")
    module = dsg.DSGModule({"subsample": 2})
    module._model = object()
    monkeypatch.setattr(dsg, "sample_frames", lambda path, max_frames: [
        np.full((32, 32, 3), frame, dtype=np.uint8) for frame in range(max_frames)
    ])
    monkeypatch.setattr(module, "_decompose", lambda caption: [(1, "Dog?", [])])
    monkeypatch.setattr(module, "_verify", lambda image, question: bool(image.getpixel((0, 0))[0]))
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.dsg_score == 0.5


def test_dsg_invalid_graphs():
    import pytest

    from ayase.modules.dsg import _graph

    for payload in [
        '[{"id": 1, "question": "Dog?", "parents": [9]}]',
        '[{"id": 1, "question": "Dog?", "parents": [1]}]',
        '[{"id": 2, "question": "Dog?", "parents": []},'
        '{"id": 2, "question": "Cat?", "parents": []}]',
    ]:
        with pytest.raises(ValueError):
            _graph(payload)
