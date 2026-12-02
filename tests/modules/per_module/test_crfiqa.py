"""Tests for crfiqa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_crfiqa_basics():
    from ayase.modules.crfiqa import CRFIQAModule

    _test_module_basics(CRFIQAModule, "crfiqa")


def test_crfiqa_image(image_sample):
    from ayase.modules.crfiqa import CRFIQAModule

    image_sample.quality_metrics = QualityMetrics()
    m = CRFIQAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample


def test_crfiqa_video(video_sample):
    from ayase.modules.crfiqa import CRFIQAModule

    video_sample.quality_metrics = QualityMetrics()
    m = CRFIQAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_no_detection_leaves_quality_unset(image_sample):
    import numpy as np
    from unittest.mock import Mock
    from ayase.modules.crfiqa import CRFIQAModule

    module = CRFIQAModule()
    module._model = Mock()
    module._detector = Mock()
    module._detector.detect.return_value = (np.empty((0, 5)), None)
    assert module.process(image_sample).quality_metrics is None
    module._model.assert_not_called()


def test_test_mode_skips_setup_and_missing_input(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.crfiqa import CRFIQAModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = CRFIQAModule()
    module.setup()
    module.on_mount()
    sample = Sample(path=tmp_path / "missing.avi", is_video=True)
    result = module.process(sample)
    assert result is sample
    assert getattr(result.quality_metrics, "crfiqa_score", None) is None
