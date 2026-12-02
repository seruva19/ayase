"""Tests for contrique module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_contrique_basics():
    from ayase.modules.contrique import CONTRIQUEModule

    _test_module_basics(CONTRIQUEModule, "contrique")


def test_contrique_image(image_sample):
    from ayase.modules.contrique import CONTRIQUEModule

    image_sample.quality_metrics = QualityMetrics()
    m = CONTRIQUEModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample


def test_contrique_video(video_sample):
    from ayase.modules.contrique import CONTRIQUEModule

    video_sample.quality_metrics = QualityMetrics()
    m = CONTRIQUEModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_ridge_combines_both_scales(image_sample, monkeypatch):
    import numpy as np
    import torch
    from ayase.modules import contrique

    module = contrique.CONTRIQUEModule()
    module._encoder = object()
    module._device = "cpu"
    module._ridge = (np.array([2.0, -1.0]), 4.0)
    monkeypatch.setattr(
        contrique, "frame_features", lambda *args: (torch.tensor([[3.0]]), torch.tensor([[2.0]]))
    )
    assert module.process(image_sample).quality_metrics.contrique_score == 8.0


def test_test_mode_skips_setup_and_missing_input(tmp_path, monkeypatch):
    from ayase.models import Sample
    from ayase.modules.contrique import CONTRIQUEModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = CONTRIQUEModule()
    module.setup()
    module.on_mount()
    sample = Sample(path=tmp_path / "missing.avi", is_video=True)
    result = module.process(sample)
    assert result is sample
    assert getattr(result.quality_metrics, "contrique_score", None) is None


def test_cached_ridge_must_match_upstream_bytes(tmp_path):
    import hashlib
    import pytest
    from ayase.config import download_model_file

    path = tmp_path / "Koniq.save"
    path.write_bytes(b"local bytes")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert download_model_file(path.name, "unused", str(tmp_path), sha256=digest) == path
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_model_file(path.name, "unused", str(tmp_path), sha256="0" * 64)
    assert path.read_bytes() == b"local bytes"


def test_hash_mismatch_leaves_cache_empty(tmp_path):
    import pytest
    from ayase.config import download_model_file

    source = tmp_path / "source.save"
    source.write_bytes(b"unexpected contents")
    cache = tmp_path / "models"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_model_file("regressor.save", source.as_uri(), str(cache), sha256="0" * 64)
    assert not list(cache.iterdir())
