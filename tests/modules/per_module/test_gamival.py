"""Tests for gamival module."""

import pytest

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_gamival_basics():
    from ayase.modules.gamival import GAMIVALModule
    _test_module_basics(GAMIVALModule, "gamival")


def test_gamival_image(image_sample):
    from ayase.modules.gamival import GAMIVALModule
    image_sample.quality_metrics = QualityMetrics()
    m = GAMIVALModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample


def test_gamival_video(video_sample):
    from ayase.modules.gamival import GAMIVALModule
    video_sample.quality_metrics = QualityMetrics()
    m = GAMIVALModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_rejects_incomplete_nss_vector():
    import numpy as np
    from ayase.modules.gamival import GAMIVALModule

    with pytest.raises(ValueError, match="NSS"):
        GAMIVALModule().score_features(np.zeros((1, 1155)), None)


def test_combines_pooled_nss_and_ndnet(monkeypatch):
    import numpy as np
    from ayase.modules import gamival

    module = gamival.GAMIVALModule()
    module._encoder, module._device, module._parameters = None, None, {}
    monkeypatch.setattr("ayase.classical_vqa.frame_embeddings", lambda *args, **kw: np.ones(1024))
    monkeypatch.setattr(gamival, "predict_rbf", lambda model, x: x)
    x = module.score_features(np.full((3, 1156), 2.), None)
    assert x.shape == (2180,) and np.all(x[:1156] == 2) and np.all(x[1156:] == 1)
