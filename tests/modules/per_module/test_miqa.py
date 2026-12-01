import math

from tests.modules.conftest import _test_module_basics


def test_miqa_mock_inference_and_missing_backend(image_sample, monkeypatch):
    from ayase.modules.miqa import MIQAModule

    _test_module_basics(MIQAModule, "miqa")
    module = MIQAModule({"task": "segmentation", "test_mode": True})
    module.setup()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    module._model = object()
    monkeypatch.setattr(module, "_score_image", lambda image: math.nan)
    assert module.process(image_sample).quality_metrics is None
    monkeypatch.setattr(module, "_score_image", lambda image: 0.72)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.miqa_machine_score == 0.72

def test_miqa_cache_rejects_same_size_corruption(tmp_path, monkeypatch):
    import pytest

    from ayase.modules import _iqa_checkpoint

    path = tmp_path / "checkpoint.pth"
    path.write_bytes(b"abc")
    monkeypatch.setattr(_iqa_checkpoint, "download_model_file", lambda *args: path)
    assert _iqa_checkpoint.cached_checkpoint(tmp_path, path.name, "unused", 3) == path

    path.write_bytes(b"abd")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _iqa_checkpoint.cached_checkpoint(tmp_path, path.name, "unused", 3)
