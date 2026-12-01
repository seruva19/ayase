import pytest

from tests.modules.conftest import _test_module_basics


def test_q_insight_reads_answer_json(image_sample, monkeypatch):
    from ayase.modules.q_insight import QInsightModule

    _test_module_basics(QInsightModule, "q_insight")
    module = QInsightModule({"test_mode": True})
    module.setup()
    assert module.process(image_sample).quality_metrics is None
    module._model = object()
    monkeypatch.setattr(module, "_generate", lambda frame: '<answer>{"rating":4.25}</answer>')
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.q_insight_score == pytest.approx(4.25)


@pytest.mark.parametrize("response", ['{"rating":true}', '{"rating":5.5}', '{"score":2.5}', '{"rating":'])
def test_q_insight_rejects_invalid_json_scores(response):
    from ayase.modules._image_grpo_iqa import parse_rating

    assert parse_rating(response, "rating") is None
