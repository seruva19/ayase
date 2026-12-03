"""Reference and missing-input behavior for behavioral_embedding."""

import numpy as np
import pytest

from ..conftest import _test_module_basics
from ayase.modules.behavioral_embedding import BehavioralEmbeddingModule


def test_basics(video_sample):
    _test_module_basics(BehavioralEmbeddingModule, "behavioral_embedding")
    assert BehavioralEmbeddingModule().process(video_sample).quality_metrics is None


def test_matching_trajectories(video_sample, monkeypatch):
    module = BehavioralEmbeddingModule()
    values = np.stack([np.arange(6.), np.arange(6.) ** 2], axis=1)
    video_sample.reference_path = video_sample.path
    monkeypatch.setattr(module, "extractor", object(), raising=False)
    monkeypatch.setattr(module, "trajectory", lambda path: (np.arange(6.) / 25, values, 25))
    assert module.process(video_sample).quality_metrics.behavioral_embedding_distance == pytest.approx(0., abs=1e-8)
