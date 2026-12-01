"""Tests for finevq module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_finevq_basics():
    from ayase.modules.finevq_raw import FineVQModule
    _test_module_basics(FineVQModule, "finevq_raw")

def test_finevq_image(image_sample):
    from ayase.modules.finevq_raw import FineVQModule
    image_sample.quality_metrics = QualityMetrics()
    m = FineVQModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_finevq_video(video_sample):
    from ayase.modules.finevq_raw import FineVQModule
    video_sample.quality_metrics = QualityMetrics()
    m = FineVQModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample

def test_finevq_writes_native_score(video_sample, monkeypatch):
    from ayase.modules import finevq_raw

    module = finevq_raw.FineVQModule({"motion_frames": 20})
    module._regressor = (None, None)

    def predict(model, tokenizer, path, subsample, prompt, answer, *, motion_frames):
        assert motion_frames == 20
        assert answer.endswith("excellent.")
        return 61.2

    monkeypatch.setattr(finevq_raw, "predict_regression", predict)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.finevq_native_score == 61.2
    assert video_sample.quality_metrics.finevq_raw_mean == 61.2


def test_internvl_rejects_modified_source(tmp_path, monkeypatch):
    import pytest
    from ayase import _internvl_regression as runtime

    code = tmp_path / "source.py"
    code.write_text("invalid source")
    monkeypatch.setattr(runtime, "download_model_file", lambda *args: code)
    with pytest.raises(ValueError, match="checksum mismatch"):
        runtime._verified_source("FineVQ", tmp_path)

def test_internvl_loads_nested_relative_imports(tmp_path):
    from ayase import _internvl_regression as runtime

    (tmp_path / "modeling_internvl_chat.py").write_text(
        "from .helper import InternVLChatModel\n", encoding="utf-8"
    )
    (tmp_path / "helper.py").write_text(
        "from .nested import InternVLChatModel\n", encoding="utf-8"
    )
    (tmp_path / "nested.py").write_text("class InternVLChatModel: pass\n", encoding="utf-8")
    (tmp_path / "tokenization_internlm2.py").write_text(
        "class InternLM2Tokenizer: pass\n", encoding="utf-8"
    )
    model, tokenizer = runtime._source_classes(tmp_path)
    assert model.__name__ == "InternVLChatModel"
    assert tokenizer.__name__ == "InternLM2Tokenizer"
