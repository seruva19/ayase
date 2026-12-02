"""Tests for modularbvqa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_modularbvqa_basics():
    from ayase.modules.clip_slowfast_vq import ModularBVQAModule

    _test_module_basics(ModularBVQAModule, "clip_slowfast_vq")


def test_modularbvqa_image(image_sample):
    from ayase.modules.clip_slowfast_vq import ModularBVQAModule

    image_sample.quality_metrics = QualityMetrics()
    m = ModularBVQAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample


def test_modularbvqa_video(video_sample):
    from ayase.modules.clip_slowfast_vq import ModularBVQAModule

    video_sample.quality_metrics = QualityMetrics()
    m = ModularBVQAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_joint_affine_quality():
    import torch
    from ayase.modules.clip_slowfast_vq import _joint_quality

    # The scale is sqrt(abs((-2) * 8)), and the mean bias is 1.
    value = _joint_quality(torch.tensor(3.0), torch.tensor([-3.0, 4.0]), torch.tensor([7.0, -2.0]))
    assert value.item() == 13.0


def test_test_mode_skips_setup_and_missing_input(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.clip_slowfast_vq import ModularBVQAModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = ModularBVQAModule()
    module.setup()
    module.on_mount()
    sample = Sample(path=tmp_path / "missing.avi", is_video=True)
    result = module.process(sample)
    assert result is sample
    assert getattr(result.quality_metrics, "clip_slowfast_vq_score", None) is None
