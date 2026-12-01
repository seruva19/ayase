"""Tests for mm_pcqa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_mm_pcqa_basics():
    from ayase.modules.mm_pcqa import MMPCQAModule
    _test_module_basics(MMPCQAModule, "mm_pcqa")

def test_mm_pcqa_image(image_sample):
    from ayase.modules.mm_pcqa import MMPCQAModule
    image_sample.quality_metrics = QualityMetrics()
    m = MMPCQAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_mm_pcqa_video(video_sample):
    from ayase.modules.mm_pcqa import MMPCQAModule
    video_sample.quality_metrics = QualityMetrics()
    m = MMPCQAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample

def test_mm_pcqa_routes_projection_and_points_for_both_extensions(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    torch = pytest.importorskip("torch")

    from ayase.models import Sample
    from ayase.modules import mm_pcqa

    module = mm_pcqa.MMPCQAModule({"render_size": 32})
    points = np.array([[-1, -1, 0], [1, 1, 0], [-1, 0, -1], [1, 0, 1]])
    monkeypatch.setattr(mm_pcqa, "_read_cloud", lambda path: (points, np.zeros_like(points)))

    def model(images, patches):
        assert images.shape == (1, 4, 3, 32, 32)
        assert images.min() < 0 < images.max()
        assert patches.shape == (1, 6, 3, 2048)
        return torch.tensor(3.125)

    module._model = model
    for suffix in (".ply", ".pcd"):
        sample = Sample(path=tmp_path / ("cloud" + suffix), is_video=False)
        assert module.process(sample) is sample
        assert sample.quality_metrics.mm_pcqa_score == 3.125


def test_mm_pcqa_is_implemented_with_hf_mirror_and_verifies_checksum(tmp_path, monkeypatch):
    from ayase.modules import mm_pcqa

    assert mm_pcqa.MMPCQAModule.resolved_implementation_status() == "implemented"
    assert "huggingface.co/AkaneTendo25/ayase-assets" in mm_pcqa.MMPCQAModule.models[0]["url"]

    bad_ckpt = tmp_path / "WPC.pth"
    bad_ckpt.write_bytes(b"corrupted")
    monkeypatch.setattr(mm_pcqa, "download_model_file", lambda rel, url, root: bad_ckpt)

    mod = mm_pcqa.MMPCQAModule({"models_dir": str(tmp_path)})
    monkeypatch.setenv("AYASE_TEST_MODE", "0")
    mod.setup()
    assert mod._model is None
