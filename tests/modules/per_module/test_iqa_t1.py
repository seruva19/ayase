import numpy as np
import pytest

from tests.modules.conftest import _test_module_basics


def test_iqa_t1_tool_maps_are_deterministic():
    from ayase.modules.iqa_t1 import _TOOLS, _tool_map

    flat = np.full((32, 32, 3), 128, dtype=np.uint8)
    textured = np.random.default_rng(42).integers(0, 256, flat.shape, dtype=np.uint8)
    for tool in _TOOLS:
        result = _tool_map(textured, tool)
        assert result.shape == flat.shape[:2]
        assert result.dtype == np.uint8
        assert np.any(result)
        np.testing.assert_array_equal(result, _tool_map(textured, tool))
    assert not np.any(_tool_map(flat, "GradientMagnitudeMap"))
    assert not np.any(_tool_map(flat, "NoiseResidualMap"))
    spectrum = _tool_map(flat, "FourierMagnitudeSpectrum")
    assert spectrum[16, 16] >= 254 and np.count_nonzero(spectrum) == 1


def test_iqa_t1_tool_loop_and_video_mos(video_sample, monkeypatch):
    from ayase.modules.iqa_t1 import IQAT1Module

    _test_module_basics(IQAT1Module, "iqa_t1")
    module = IQAT1Module({"subsample": 2, "test_mode": True})
    module.setup()
    assert module.process(video_sample).quality_metrics is None
    module._model = module._processor = object()
    monkeypatch.setattr(module, "_base_prompt", lambda: "base")
    answers = iter([
        "<NoiseResidualMap>ignored", '<answer_start>{"score": 4.5}<answer_end>',
        '<answer_start>{"score": 3.5}<answer_end>',
    ])
    calls = []

    def generate(prompt, images, allow_tools):
        calls.append((prompt, len(images), allow_tools))
        return next(answers)

    monkeypatch.setattr(module, "_generate", generate)
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.iqa_t1_score == pytest.approx(4.0)
    assert [count for _, count, _ in calls] == [1, 2, 1]
    assert "<NoiseResidualMap><|vision_start|>" in calls[1][0]


@pytest.mark.parametrize("answer", ['Score 5', '<answer_start>{"score": 5.1}<answer_end>',
                                    '<answer_start>{"score": true}<answer_end>'])
def test_iqa_t1_rejects_malformed_mos(answer):
    from ayase.modules.iqa_t1 import _mos

    assert _mos(answer) is None
