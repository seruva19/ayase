"""Tests for scene_detection module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_scene_detection_basics():
    from ayase.modules.scene_detection import SceneDetectionModule
    _test_module_basics(SceneDetectionModule, "scene_detection")

def test_scene_detection_video(video_sample):
    from ayase.modules.scene_detection import SceneDetectionModule
    video_sample.quality_metrics = QualityMetrics()
    m = SceneDetectionModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample

def test_scene_detection_converts_one_cut_run_into_two_scenes(video_sample, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import cv2
    import numpy as np
    import pytest
    from ayase.modules.scene_detection import SceneDetectionModule

    frames = [np.full((8, 8, 3), color, dtype=np.uint8) for color in (0, 0, 255, 255)]
    capture = Mock()
    capture.get.return_value = 2.0
    capture.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
    module = SceneDetectionModule()
    probabilities = np.array([0.0, 0.9, 0.9, 0.0])
    to_scenes = Mock(return_value=np.array([[0, 1], [3, 3]]))
    module._model = SimpleNamespace(predict_frames=Mock(), predictions_to_scenes=to_scenes)
    module._ml_available = True

    def predict(decoded, predict_frames):
        assert np.stack(decoded).shape == (4, 27, 48, 3)
        assert np.all(decoded[1] == 0) and np.all(decoded[2] == 255)
        return probabilities, probabilities

    monkeypatch.setattr(module, "_predict_decoded", predict)
    assert module.process(video_sample) is video_sample
    capture.release.assert_called_once()
    to_scenes.assert_called_once()
    actual, threshold = to_scenes.call_args.args
    np.testing.assert_array_equal(actual, probabilities)
    assert threshold == 0.5
    assert video_sample.quality_metrics.scene_detection_count == 2
    assert video_sample.quality_metrics.avg_scene_duration == 1.0
    assert video_sample.quality_metrics.scene_stability == pytest.approx(1 / 3.5)
