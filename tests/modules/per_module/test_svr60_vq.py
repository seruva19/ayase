"""Tests for videval module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_videval_basics():
    from ayase.modules.svr60_vq import VIDEVALModule
    _test_module_basics(VIDEVALModule, "svr60_vq")

def test_videval_image(image_sample):
    from ayase.modules.svr60_vq import VIDEVALModule
    image_sample.quality_metrics = QualityMetrics()
    m = VIDEVALModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_videval_video(video_sample):
    from ayase.modules.svr60_vq import VIDEVALModule
    video_sample.quality_metrics = QualityMetrics()
    m = VIDEVALModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_rejects_incomplete_feature_vector():
    import numpy as np
    import pytest
    from ayase.modules.svr60_vq import VIDEVALModule

    with pytest.raises(ValueError, match="60 ordered"):
        VIDEVALModule().score_features(np.zeros((1, 54)), None)


def test_private_octave_receives_relocated_prefix(monkeypatch, tmp_path):
    from ayase import classical_vqa

    prefix = tmp_path / "private"
    exe = prefix / "bin" / "octave-cli"
    monkeypatch.setattr(classical_vqa.shutil, "which", lambda name: None)
    monkeypatch.setattr(classical_vqa, "ensure_managed_native_environment", lambda *args: exe)
    monkeypatch.setattr(classical_vqa, "managed_native_executable", lambda *args: exe)
    binary, env = classical_vqa.octave_runtime(tmp_path)
    assert binary == str(exe)
    assert env["OCTAVE_HOME"] == str(prefix)
