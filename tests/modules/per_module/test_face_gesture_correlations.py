"""Reference and missing-input behavior for face_gesture_correlations."""

import numpy as np
import pytest

from ..conftest import _test_module_basics
from ayase.modules.face_gesture_correlations import FaceGestureCorrelationsModule


def test_basics(video_sample):
    _test_module_basics(FaceGestureCorrelationsModule, "face_gesture_correlations")
    assert FaceGestureCorrelationsModule().process(video_sample).quality_metrics is None


def test_matching_trajectories(video_sample, monkeypatch):
    module = FaceGestureCorrelationsModule()
    values = np.random.default_rng(23).normal(size=(6, 67))
    video_sample.reference_path = video_sample.path
    monkeypatch.setattr(module, "extractor", object(), raising=False)
    monkeypatch.setattr(module, "trajectory", lambda path: (np.arange(6.) / 25, values, 25))
    assert module.process(video_sample).quality_metrics.face_gesture_correlation == pytest.approx(1., abs=1e-8)
