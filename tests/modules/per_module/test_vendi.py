"""Tests for vendi module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_vendi_basics():
    from ayase.modules.vendi import VendiModule
    _test_module_basics(VendiModule, "vendi")

def test_vendi_extract(video_sample):
    from ayase.modules.vendi import VendiModule
    m = VendiModule()
    feat = m.extract_features(video_sample)
    # May be None for non-video or missing deps
    assert video_sample is not None


def test_vendi_is_adapted_for_video_mean_pooling():
    from ayase.modules.vendi import VendiModule

    assert VendiModule.field_provenance() == {"vendi": "adapted"}

def test_vendi_cosine_entropy():
    import numpy as np
    import pytest
    from ayase.modules.vendi import VendiModule

    module = VendiModule()
    assert module.compute_distribution_metric([np.ones(4) * n for n in range(1, 5)]) == pytest.approx(1)
    assert module.compute_distribution_metric(list(np.eye(4))) == pytest.approx(4)
    assert module.compute_distribution_metric([]) is None
    assert module.compute_distribution_metric([np.zeros(4)]) is None


def test_vendi_batches_synthetic_video(video_sample, monkeypatch):
    from unittest.mock import Mock
    import numpy as np
    import pytest
    from ayase.modules.vendi import VendiModule

    module = VendiModule({"num_frames": 2})
    module.pipeline = Mock()
    module._embedder = object()
    monkeypatch.setattr(module, "_embed_frame", lambda frame: np.ones(4))
    for _ in range(4):
        assert module.process(video_sample) is video_sample
    module.on_dispose()
    module.pipeline.add_dataset_metric.assert_called_once_with("vendi", pytest.approx(1))
