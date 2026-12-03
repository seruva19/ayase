"""Reference and missing-input behavior for fdd."""

import numpy as np
import pytest

from ..conftest import _test_module_basics
from ayase.modules.fdd import FDDModule


def test_basics(video_sample):
    _test_module_basics(FDDModule, "fdd")
    assert FDDModule().process(video_sample).quality_metrics is None


def test_matching_trajectories(video_sample, monkeypatch):
    module = FDDModule()
    values = np.arange(6.)[:, None, None]
    video_sample.reference_path = video_sample.path
    monkeypatch.setattr(module, "extractor", object(), raising=False)
    monkeypatch.setattr(module, "trajectory", lambda path: (np.arange(6.) / 25, values, 25))
    assert module.process(video_sample).quality_metrics.fdd == pytest.approx(0., abs=1e-8)


def test_doubled_amplitude_has_fourfold_variance():
    module = FDDModule()
    values = np.arange(6.)[:, None, None]
    times = np.arange(6.) / 25
    assert module.compare((times, values, 25), (times, 2 * values, 25))["fdd"] == pytest.approx(np.log(4))
