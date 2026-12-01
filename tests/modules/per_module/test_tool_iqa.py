import numpy as np
import pytest

from tests.modules.conftest import _test_module_basics


def test_tool_iqa_magnifier_clips_bounds_and_gamma_changes_dark_patch():
    from PIL import Image

    from ayase.modules.tool_iqa import gamma_correct, magnifier

    image = Image.new("RGB", (10, 8), (32, 32, 32))
    crop = magnifier(image, (-4, -2, 6, 12), zoom=2)
    assert crop.size == (12, 16)
    assert crop.getpixel((0, 0)) == (32, 32, 32)
    assert np.asarray(gamma_correct(image, 0.5)).mean() > 32
    assert np.asarray(gamma_correct(image, 1.8)).mean() < 32
    with pytest.raises(ValueError):
        magnifier(image, (12, 0, 20, 3))


def test_tool_iqa_uses_both_tools_then_scores(image_sample, monkeypatch):
    from ayase.modules.tool_iqa import ToolIQAModule

    _test_module_basics(ToolIQAModule, "tool_iqa")
    module = ToolIQAModule({"test_mode": True})
    module.setup()
    assert module.process(image_sample).quality_metrics is None
    module._model = module._processor = object()
    replies = iter([
        "<answer>Some noise in the shadows.</answer>",
        '<tool_call>{"name":"image_zoom_in_tool","arguments":{"bbox_2d":[-50,0,500,500]}}</tool_call>',
        '<tool_call>{"name":"image_exposure_tool","arguments":{"mode":"brighten"}}</tool_call>',
        "<answer>3.75</answer>",
    ])
    counts = []

    def generate(_messages, images):
        counts.append(len(images))
        return next(replies)

    monkeypatch.setattr(module, "_generate", generate)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.tool_iqa_score == 3.75
    assert counts == [1, 1, 2, 3]


def test_tool_iqa_hard_caps_requests(monkeypatch):
    from PIL import Image

    from ayase.modules.tool_iqa import ToolIQAModule

    module = ToolIQAModule({"max_tool_calls": 99})
    counts = []

    def generate(_messages, images):
        counts.append(len(images))
        if len(counts) == 1:
            return "<answer>Review complete.</answer>"
        return '<tool_call>{"name":"image_exposure_tool","arguments":{"mode":"brighten"}}</tool_call>'

    monkeypatch.setattr(module, "_generate", generate)
    assert module._inspect_and_score(Image.new("RGB", (8, 8))) is None
    assert counts == [1, 1, 2, 3, 4, 5]
