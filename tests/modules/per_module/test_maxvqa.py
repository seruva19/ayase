"""Tests for maxvqa module."""

from ..conftest import _test_module_basics
from ayase.models import QualityMetrics


def test_maxvqa_basics():
    from ayase.modules.maxvqa import MaxVQAModule
    _test_module_basics(MaxVQAModule, "maxvqa")

def test_maxvqa_image(image_sample):
    from ayase.modules.maxvqa import MaxVQAModule
    image_sample.quality_metrics = QualityMetrics()
    m = MaxVQAModule()
    m.on_mount()
    result = m.process(image_sample)
    assert result is image_sample

def test_maxvqa_video(video_sample):
    from ayase.modules.maxvqa import MaxVQAModule
    video_sample.quality_metrics = QualityMetrics()
    m = MaxVQAModule()
    m.on_mount()
    result = m.process(video_sample)
    assert result is video_sample


def test_maxvqa_test_mode_does_not_load_models(monkeypatch):
    from ayase.modules.maxvqa import MaxVQAModule

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    module = MaxVQAModule()
    monkeypatch.setattr(module, "_setup_models", lambda: (_ for _ in ()).throw(AssertionError()))
    module.setup()
    assert not module._ml_available


def test_maxvqa_prompt_pair_probability_matches_reference():
    import torch
    from ayase.modules.maxvqa import _make_head

    torch.manual_seed(41)
    head = _make_head().eval()
    features = torch.randn(1, 2, 3, 1792)
    text = torch.randn(32, 1024)
    with torch.inference_mode():
        actual = head(features, text)
        visual = head.implicit_mlp(features)[..., :1024] + features[..., :1024]
        reference = torch.sigmoid(2 * (visual @ (text[:16] - text[16:]).T)).mean((1, 2))
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)


def test_maxvqa_populates_overall_and_axes(video_sample, monkeypatch):
    from ayase.modules.maxvqa import MaxVQAModule, _POSITIVE

    module = MaxVQAModule()
    module._ml_available = True
    monkeypatch.setattr(module, "_predict", lambda path: [index / 20 for index in range(16)])
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.maxvqa_score == 0.0
    assert video_sample.metadata["maxvqa_axes"] == {
        axis: index / 20 for index, axis in enumerate(_POSITIVE)
    }


def test_maxvqa_rejects_invalid_scores(video_sample, monkeypatch):
    from ayase.modules.maxvqa import MaxVQAModule

    module = MaxVQAModule()
    module._ml_available = True
    monkeypatch.setattr(module, "_predict", lambda path: [float("nan")] * 16)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics is None
    assert "maxvqa_axes" not in video_sample.metadata


def test_maxvqa_skips_images_and_decode_failures(image_sample, video_sample, monkeypatch):
    from ayase.modules.maxvqa import MaxVQAModule

    module = MaxVQAModule()
    module._ml_available = True
    calls = []

    def fail(path):
        calls.append(path)
        raise ValueError("invalid video")

    monkeypatch.setattr(module, "_predict", fail)
    assert module.process(image_sample) is image_sample
    assert calls == []
    assert module.process(video_sample) is video_sample
    assert calls == [video_sample.path]
    assert video_sample.quality_metrics is None


def test_maxvqa_text_features_respects_openclip_layouts():
    import types

    import torch

    from ayase.modules.maxvqa import _text_features

    class FakeTransformer:
        def __init__(self, tf_batch_first, attn_batch_first):
            if tf_batch_first is not None:
                self.batch_first = tf_batch_first
            if attn_batch_first is not None:
                self.resblocks = [types.SimpleNamespace(attn=types.SimpleNamespace(batch_first=attn_batch_first))]
            else:
                self.resblocks = [types.SimpleNamespace(attn=types.SimpleNamespace())]
            self.seen_shape = None

        def get_cast_dtype(self):
            return torch.float32

        def __call__(self, x, attn_mask=None):
            self.seen_shape = tuple(x.shape)
            return x

    class FakeClip:
        def __init__(self, tf_batch_first, attn_batch_first):
            self.transformer = FakeTransformer(tf_batch_first, attn_batch_first)
            self.positional_embedding = torch.zeros(7, 4)
            self.attn_mask = torch.zeros(7, 7)
            self.ln_final = lambda x: x
            self.text_projection = torch.eye(4)

    prompts = torch.randn(3, 7, 4)
    tokens = torch.tensor([[1, 2, 0, 0, 0, 0, 0], [1, 3, 0, 0, 0, 0, 0], [1, 4, 0, 0, 0, 0, 0]])

    cases = [
        # OpenCLIP 2.x: no transformer.batch_first, attn.batch_first=False -> seq-first (L, N, D)
        (None, False, (7, 3, 4)),
        # OpenCLIP 3.x: transformer.batch_first=True -> batch-first (N, L, D)
        (True, True, (3, 7, 4)),
        # OpenCLIP 3.x explicit seq-first: transformer.batch_first=False -> seq-first (L, N, D)
        (False, False, (7, 3, 4)),
        # OpenCLIP 4.x: no transformer.batch_first, attn.batch_first=True or omitted -> batch-first (N, L, D)
        (None, True, (3, 7, 4)),
        (None, None, (3, 7, 4)),
    ]
    for tf_bf, attn_bf, expected_shape in cases:
        clip = FakeClip(tf_bf, attn_bf)
        out = _text_features(clip, prompts, tokens)
        assert clip.transformer.seen_shape == expected_shape
        assert out.shape == (3, 4)
