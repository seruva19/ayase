"""Offline tests for QUASAR scoring and assets."""

from unittest.mock import Mock

import numpy as np
import pytest

from ..conftest import _test_module_basics


def test_quasar_basics():
    from ayase.modules.quasar import QUASARModule

    _test_module_basics(QUASARModule, "quasar")


def test_quasar_packaged_anchors():
    from ayase.modules.quasar import QUASARModule

    anchors = QUASARModule._load_anchors()
    assert anchors.shape == (2, 2, 1024)
    np.testing.assert_allclose(np.linalg.norm(anchors, axis=-1), 1.0)
    assert np.all(np.linalg.norm(anchors[:, 0] - anchors[:, 1], axis=-1) > 0)


def test_quasar_video_mean_and_determinism(video_sample, monkeypatch):
    from ayase import image
    from ayase.modules.quasar import QUASARModule

    module = QUASARModule()
    module._anchors = np.array([[[1, 0], [-1, 0]], [[0, 1], [0, -1]]])
    frames = Mock(return_value=[0, 1, 2])
    monkeypatch.setattr(image, "sample_frames", frames)
    monkeypatch.setattr(
        module, "_embed", lambda frame: np.array([(1, 0), (0, 1), (0, 0)][frame])
    )

    assert module.process(video_sample) is video_sample
    frames.assert_called_once_with(video_sample.path, max_frames=8, color="rgb")
    expected = (0.5 + 1.0 / (1.0 + np.exp(-2 / 0.07))) / 2
    metrics = video_sample.quality_metrics
    assert 0 < metrics.quasar_quality_score < 1
    assert metrics.quasar_quality_score == pytest.approx(expected)
    assert metrics.quasar_aesthetic_score == pytest.approx(expected)
    assert module.process(video_sample).quality_metrics.quasar_quality_score == expected


def test_quasar_test_mode_skips_loading(image_sample, monkeypatch):
    from ayase.modules.quasar import QUASARModule

    module = QUASARModule({"test_mode": True})
    load = Mock(side_effect=AssertionError("attempted network access"))
    monkeypatch.setattr(module, "_load_visual", load)
    module.setup()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    load.assert_not_called()
