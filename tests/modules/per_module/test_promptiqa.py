"""Tests for promptiqa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_promptiqa_basics():
    from ayase.modules.promptiqa import PromptIQAModule
    _test_module_basics(PromptIQAModule, "promptiqa")

def test_promptiqa_image(image_sample):
    from ayase.modules.promptiqa import PromptIQAModule
    image_sample.quality_metrics = QualityMetrics()
    m = PromptIQAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_promptiqa_video(video_sample):
    from ayase.modules.promptiqa import PromptIQAModule
    video_sample.quality_metrics = QualityMetrics()
    m = PromptIQAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_test_mode_skips_prompt_and_checkpoint_downloads(monkeypatch):
    from ayase.modules import promptiqa

    def unexpected(*args, **kwargs):
        raise AssertionError("test mode attempted to download a model")

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    monkeypatch.setattr(promptiqa, "download_model_file", unexpected)
    module = promptiqa.PromptIQAModule()
    module.setup()
    assert not module._ml_available


def test_prompt_pairs_reach_model_and_frames_are_averaged(monkeypatch, tmp_path, image_sample):
    import numpy as np
    import torch

    from ayase.modules import promptiqa
    from ayase.pipeline import PipelineModule
    from ayase.third_party.promptiqa import model as architecture

    images = np.zeros((10, 500, 500, 3), dtype=np.uint8)
    scores = np.linspace(0.05, 0.95, 10, dtype=np.float32)
    archive = tmp_path / "prompts.npz"
    np.savez_compressed(archive, images=images, scores=scores)

    class Model:
        def __init__(self):
            self.prompt_feature = {}
            self.seen = []

        def load_state_dict(self, state, strict):
            assert strict and list(state) == ["weight"]

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

        def forward_prompt(self, image, score, name):
            assert image.shape == (1, 3, 224, 224)
            assert torch.all(image == -1)
            self.seen.append(score.item())
            self.prompt_feature[name] = torch.full((1, 1, 128), score.item())

        def inference(self, image, name):
            assert self.prompt_feature[name].shape == (1, 10, 128)
            return (image.mean() + 1) / 2

    model = Model()
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)
    monkeypatch.setattr(PipelineModule, "_global_test_mode", False)
    monkeypatch.setattr(architecture, "PromptIQA", lambda: model)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {"state_dict": {"module.weight": 0}})
    monkeypatch.setattr(promptiqa, "resolve_torch_device", lambda requested: "cpu")
    monkeypatch.setattr(
        promptiqa, "download_model_file",
        lambda path, *args, **kwargs: archive if path.endswith(".npz") else tmp_path / "model",
    )
    monkeypatch.setattr(
        promptiqa, "sample_frames",
        lambda *args, **kwargs: [np.zeros((4, 4, 3), dtype=np.uint8),
                                 np.full((4, 4, 3), 255, dtype=np.uint8)],
    )
    module = promptiqa.PromptIQAModule()
    module.setup()
    assert module._ml_available
    assert np.allclose(model.seen, scores)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.promptiqa_score == 0.5


def test_no_frames_or_invalid_frame_do_not_set_score(monkeypatch, image_sample):
    from ayase.modules import promptiqa

    module = promptiqa.PromptIQAModule()
    module._ml_available = True
    module._metric = object()
    for frames in ([], [None]):
        monkeypatch.setattr(promptiqa, "sample_frames", lambda *args, **kwargs: frames)
        assert module.process(image_sample) is image_sample
        assert image_sample.quality_metrics is None
