"""Tests for vqathinker module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_vqathinker_basics():
    from ayase.modules.vqathinker import VQAThinkerModule
    _test_module_basics(VQAThinkerModule, "vqathinker")

def test_vqathinker_image(image_sample):
    from ayase.modules.vqathinker import VQAThinkerModule
    image_sample.quality_metrics = QualityMetrics()
    m = VQAThinkerModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_vqathinker_video(video_sample):
    from ayase.modules.vqathinker import VQAThinkerModule
    video_sample.quality_metrics = QualityMetrics()
    m = VQAThinkerModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_author_midpoint_sampling_and_short_video():
    from ayase.modules.vqathinker import _frame_indices

    assert _frame_indices(121) == [5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115]
    assert _frame_indices(1) == [0] * 12
    import pytest
    with pytest.raises(ValueError):
        _frame_indices(0)


def test_answer_validation():
    from ayase.modules.vqathinker import _parse_rating

    assert _parse_rating("<think>4 reasons</think><answer>3.25</answer>") == 3.25
    for response in ("3.25", "<answer>6</answer>", "<answer>nan</answer>",
                     "<answer>3</answer><answer>4</answer>", "<answer>bad</answer>"):
        assert _parse_rating(response) is None


def test_process_keeps_bad_responses_and_nonvideo_unset(video_sample, image_sample):
    from ayase.modules.vqathinker import VQAThinkerModule

    module = VQAThinkerModule()
    module._model = object()
    module._predict = lambda path: None
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
    module._predict = lambda path: 4.25
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.vqathinker_score == 4.25
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None


def test_test_mode_skips_setup_download_and_execution(monkeypatch, video_sample):
    from ayase.modules.vqathinker import VQAThinkerModule

    module = VQAThinkerModule({"test_mode": True})
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: 1 / 0)
    module.setup()
    module.on_mount()
    assert module.process(video_sample) is video_sample
    assert module._model is None


def test_prompt_includes_twelve_frames_and_motion_token():
    import torch
    from ayase.modules.vqathinker import VQAThinkerModule

    class Model:
        def chat(self, tokenizer, pixels, prompt, generation, **kwargs):
            assert len(pixels) == 12
            assert prompt.count("<image>") == 13
            assert "Frame1: <image>" in prompt and "Frame12: <image>" in prompt
            assert "Motion Feature: <image>" in prompt
            assert kwargs["num_patches_list"] == [1] * 12 + [1 / 400]
            assert generation == {"max_new_tokens": 1024, "do_sample": False}
            return "<think>reason</think><answer>4.12</answer>"

    module = VQAThinkerModule()
    module._device = "cpu"
    module._model = Model()
    module._load_video = lambda path: torch.zeros(12, 3, 2, 2)
    assert module._predict("unused") == 4.12


def test_rejects_corrupt_checkpoint_shard(monkeypatch, tmp_path):
    import hashlib
    import pytest
    from ayase.modules import vqathinker

    (tmp_path / "weights.safetensors").write_bytes(b"corrupt")
    expected = hashlib.sha256(b"different").hexdigest()
    monkeypatch.setattr(vqathinker, "WEIGHT_SHA256", {"weights.safetensors": expected})
    with pytest.raises(ValueError, match="weight checksum mismatch"):
        vqathinker._verify_weights(tmp_path)


def test_sampled_video_preprocessing(video_sample):
    import torch
    from ayase.modules.vqathinker import VQAThinkerModule

    pixels = VQAThinkerModule()._load_video(video_sample.path)
    assert pixels.shape == (12, 3, 560, 560)
    assert pixels.dtype == torch.float32
    assert torch.isfinite(pixels).all()
    assert not torch.equal(pixels[0], pixels[-1])


def test_frame_preprocessing_preserves_rgb_and_imagenet_normalization(monkeypatch):
    import decord
    import numpy as np
    import torch
    from ayase.modules.vqathinker import VQAThinkerModule

    class Batch:
        def asnumpy(self):
            return np.tile(np.array([128, 64, 0], dtype=np.uint8), (12, 2, 2, 1))

    class Reader:
        def __len__(self):
            return 1

        def get_batch(self, indices):
            assert indices == [0] * 12
            return Batch()

    monkeypatch.setattr(decord, "VideoReader", lambda *args, **kwargs: Reader())
    pixels = VQAThinkerModule()._load_video("unused")
    expected = torch.tensor([
        (128 / 255 - .485) / .229,
        (64 / 255 - .456) / .224,
        (0 / 255 - .406) / .225,
    ])
    assert torch.allclose(pixels[0, :, 0, 0], expected, atol=1e-5)


def test_bad_video_does_not_write_a_score(tmp_path):
    from ayase.models import Sample
    from ayase.modules.vqathinker import VQAThinkerModule

    sample = Sample(path=tmp_path / "missing.mp4", is_video=True)
    module = VQAThinkerModule()
    module._model = object()
    module._device = "cpu"
    assert module.process(sample) is sample
    assert sample.quality_metrics is None
