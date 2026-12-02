"""Tests for faver module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_faver_basics():
    from ayase.modules.faver import FAVERModule
    _test_module_basics(FAVERModule, "faver")

def test_faver_video(video_sample):
    from ayase.modules.faver import FAVERModule
    video_sample.quality_metrics = QualityMetrics()
    m = FAVERModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_faver_averages_one_second_descriptors(monkeypatch):
    import numpy as np
    import pytest
    from ayase.modules import faver

    module = faver.FAVERModule()
    module._parameters = {}
    monkeypatch.setattr(faver, "predict_rbf", lambda m, x: x)
    windows = np.stack([np.zeros(748), np.ones(748)])
    assert np.array_equal(module.score_features(windows, None), np.full(748, 0.5))
    with pytest.raises(ValueError, match="748"):
        module.score_features(windows[:, :272], None)
