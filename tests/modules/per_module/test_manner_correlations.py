"""Reference and missing-input behavior for manner_correlations."""

import numpy as np
import pytest

from ..conftest import _test_module_basics
from ayase.modules.manner_correlations import MannerCorrelationsModule


def test_basics(video_sample):
    _test_module_basics(MannerCorrelationsModule, "manner_correlations")
    assert MannerCorrelationsModule().process(video_sample).quality_metrics is None


def test_matching_trajectories(video_sample, monkeypatch):
    module = MannerCorrelationsModule()
    values = np.stack([np.arange(6.), np.arange(6.) ** 2], axis=1)
    video_sample.reference_path = video_sample.path
    monkeypatch.setattr(module, "extractor", object(), raising=False)
    monkeypatch.setattr(module, "trajectory", lambda path: (np.arange(6.) / 25, values, 25))
    assert module.process(video_sample).quality_metrics.manner_correlation == pytest.approx(1., abs=1e-8)
