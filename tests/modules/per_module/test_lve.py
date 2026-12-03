"""Reference and missing-input behavior for lve."""

import numpy as np
import pytest

from ..conftest import _test_module_basics
from ayase.modules.lve import LVEModule


def test_basics(video_sample):
    _test_module_basics(LVEModule, "lve")
    assert LVEModule().process(video_sample).quality_metrics is None


def test_matching_trajectories(video_sample, monkeypatch):
    module = LVEModule()
    values = np.arange(6.)[:, None, None]
    video_sample.reference_path = video_sample.path
    monkeypatch.setattr(module, "extractor", object(), raising=False)
    monkeypatch.setattr(module, "trajectory", lambda path: (np.arange(6.) / 25, values, 25))
    assert module.process(video_sample).quality_metrics.lve == pytest.approx(0., abs=1e-8)


def test_missing_reference_frame_is_not_reindexed():
    module = LVEModule()
    a = (np.array([0., .04, .08]), np.zeros((3, 2, 3)), 25)
    values = np.zeros((2, 2, 3))
    values[1, 1] = [3, 4, 0]
    b = (np.array([0., .08]), values, 25)
    assert module.compare(a, b)["lve"] == 2.5
