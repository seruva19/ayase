"""Reference and missing-input behavior for mouth_opening_distance."""

import numpy as np
import pytest

from ..conftest import _test_module_basics
from ayase.modules.mouth_opening_distance import MouthOpeningDistanceModule


def test_basics(video_sample):
    _test_module_basics(MouthOpeningDistanceModule, "mouth_opening_distance")
    assert MouthOpeningDistanceModule().process(video_sample).quality_metrics is None


def test_matching_trajectories(video_sample, monkeypatch):
    module = MouthOpeningDistanceModule()
    values = np.arange(6.)
    video_sample.reference_path = video_sample.path
    monkeypatch.setattr(module, "extractor", object(), raising=False)
    monkeypatch.setattr(module, "trajectory", lambda path: (np.arange(6.) / 25, values, 25))
    assert module.process(video_sample).quality_metrics.mouth_aperture_correlation == pytest.approx(1., abs=1e-8)
