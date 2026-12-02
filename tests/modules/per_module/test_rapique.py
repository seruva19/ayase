"""Tests for rapique module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_rapique_basics():
    from ayase.modules.rapique import RAPIQUEModule
    _test_module_basics(RAPIQUEModule, "rapique")

def test_rapique_image(image_sample):
    from ayase.modules.rapique import RAPIQUEModule
    image_sample.quality_metrics = QualityMetrics()
    m = RAPIQUEModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_rapique_video(video_sample):
    from ayase.modules.rapique import RAPIQUEModule
    video_sample.quality_metrics = QualityMetrics()
    m = RAPIQUEModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_cnn_occupies_published_feature_slots(monkeypatch):
    import numpy as np
    from ayase.modules import rapique

    m = rapique.RAPIQUEModule()
    m._encoder, m._device, m._parameters = None, None, {}
    monkeypatch.setattr("ayase.classical_vqa.frame_embeddings", lambda *args: np.full(2048, 5.))
    monkeypatch.setattr(rapique, "predict_rbf", lambda model, x: x)
    x = m.score_features(np.ones((2, 3884)), None)
    assert np.all(x[:1360] == 1) and np.all(x[1360:3408] == 5) and np.all(x[3408:] == 1)
