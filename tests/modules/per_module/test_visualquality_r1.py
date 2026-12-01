import pytest

from tests.modules.conftest import _test_module_basics


def test_visualquality_r1_averages_valid_video_responses(video_sample, monkeypatch):
    from ayase.modules.visualquality_r1 import VisualQualityR1Module

    _test_module_basics(VisualQualityR1Module, "visualquality_r1")
    module = VisualQualityR1Module({"subsample": 3, "test_mode": True})
    module.setup()
    assert module.process(video_sample).quality_metrics is None
    module._model = object()
    responses = iter(["<score>2.50</score>", "<answer>invalid 4</answer>",
                      "<think>2 dimensions</think><answer>4.50</answer>"])
    monkeypatch.setattr(module, "_generate", lambda frame: next(responses))
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.visualquality_r1_score == pytest.approx(3.5)


@pytest.mark.parametrize("response", ["quality 4", "<score>5.01</score>", "<answer>0</answer>"])
def test_visualquality_r1_rejects_bad_scores(response):
    from ayase.modules._image_grpo_iqa import parse_rating

    assert parse_rating(response) is None
