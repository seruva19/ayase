"""Contracts for the text-video expert adapter."""

from unittest.mock import Mock

from ..conftest import _test_module_basics


def test_t2v_score_basics():
    from ayase.modules.t2v_generic_score import T2VScoreModule
    _test_module_basics(T2VScoreModule, "t2v_generic_score")


def test_default_leaves_unreleased_scores_unset(video_sample):
    from ayase.modules.t2v_generic_score import T2VScoreModule

    module = T2VScoreModule()
    module.setup()
    assert module.process(video_sample) is video_sample
    metrics = video_sample.quality_metrics
    assert metrics.t2v_generic_score is metrics.t2v_generic_alignment is metrics.t2v_generic_quality is None


def test_test_mode_skips_configured_model(monkeypatch):
    from ayase.modules.t2v_generic_score import T2VScoreModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = T2VScoreModule({"model_name": "unused/expert"})
    module.setup()
    assert module._t2v_model is None


def test_scalar_expert_output_only_sets_overall(video_sample):
    import numpy as np
    import torch

    from ayase.models import CaptionMetadata
    from ayase.modules.t2v_generic_score import T2VScoreModule

    module = T2VScoreModule()
    module._backend = "t2vscore"
    module._ml_available = True
    module.device = torch.device("cpu")
    module._t2v_model = Mock(return_value=torch.tensor(0.75))
    module._load_video_frames = Mock(return_value=[np.zeros((16, 16, 3), np.uint8)])
    video_sample.caption = CaptionMetadata(text="Motion", length=6)
    assert module.process(video_sample) is video_sample
    metrics = video_sample.quality_metrics
    assert metrics.t2v_generic_score == 0.75
    assert metrics.t2v_generic_alignment is metrics.t2v_generic_quality is None
