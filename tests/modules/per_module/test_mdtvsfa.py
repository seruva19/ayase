"""Tests for mdtvsfa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_mdtvsfa_basics():
    from ayase.modules.mdtvsfa import MDTVSFAModule

    _test_module_basics(MDTVSFAModule, "mdtvsfa")


def test_mdtvsfa_image(image_sample):
    from ayase.modules.mdtvsfa import MDTVSFAModule

    image_sample.quality_metrics = QualityMetrics()
    m = MDTVSFAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample


def test_mdtvsfa_video(video_sample):
    from ayase.modules.mdtvsfa import MDTVSFAModule

    video_sample.quality_metrics = QualityMetrics()
    m = MDTVSFAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_single_frame_temporal_pool():
    import torch
    import torch.nn.functional as F
    from ayase.modules.vsfa import _tp_pool

    value = torch.tensor([[1.5]])
    torch.testing.assert_close(_tp_pool(value, torch, F).flatten(), value.flatten())


def test_test_mode_skips_setup_and_missing_input(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.mdtvsfa import MDTVSFAModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = MDTVSFAModule()
    module.setup()
    module.on_mount()
    sample = Sample(path=tmp_path / "missing.avi", is_video=True)
    result = module.process(sample)
    assert result is sample
    assert getattr(result.quality_metrics, "mdtvsfa_score", None) is None
