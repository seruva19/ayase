"""Tests for vsfa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_vsfa_basics():
    from ayase.modules.vsfa import VSFAModule
    _test_module_basics(VSFAModule, "vsfa")

def test_vsfa_image(image_sample):
    from ayase.modules.vsfa import VSFAModule
    image_sample.quality_metrics = QualityMetrics()
    m = VSFAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_vsfa_video(video_sample):
    from ayase.modules.vsfa import VSFAModule
    video_sample.quality_metrics = QualityMetrics()
    m = VSFAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_vsfa_tp_pool_accepts_1d_and_2d():
    import pytest
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        pytest.skip("torch not available")
    from ayase.modules.vsfa import _tp_pool

    q_1d = torch.linspace(0.2, 0.9, 20)
    q_2d = q_1d.unsqueeze(1)
    out_1d = _tp_pool(q_1d, torch, F)
    out_2d = _tp_pool(q_2d, torch, F)
    assert out_1d.shape == (1, 1, 20)
    assert torch.allclose(out_1d, out_2d)
    assert torch.isfinite(out_1d).all()
